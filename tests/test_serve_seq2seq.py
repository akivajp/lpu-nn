'''Tests for the HTTP interface of the sequence-to-sequence server

系列変換モデルの HTTP サーバのテスト。

実際に待ち受けず、bottle の WSGI アプリケーションを直接呼び出す。
モデルは入力を大文字にして返すだけの代用品で差し替える。
'''

import io
import json
import os
import re
import subprocess
import sys
from urllib.parse import urlencode

import pytest

from lpu_nn.commands import serve_seq2seq

bottle = pytest.importorskip('bottle')


class StubModel:
    '''The subset of EncoderDecoder that the server calls

    サーバが呼び出すモデルの機能だけを備えた代用品。
    '''

    def generate(self, x, max_length=100, timeout=None):
        return [sent.upper() for sent in x]

    def restore_batch(self, batch, _to, squeeze=True):
        return batch


@pytest.fixture
def call(monkeypatch):
    '''Return a function that sends one request to the WSGI application

    WSGI アプリケーションへ要求を 1 件送る関数を返す。
    '''
    monkeypatch.setattr(serve_seq2seq, 'models', {'<b>en-ja</b>': StubModel()})
    monkeypatch.setattr(serve_seq2seq, 'logpath', None)
    monkeypatch.setattr(serve_seq2seq, 'MAX_LENGTH', 12)

    def send(path, **params):
        body = urlencode(params, doseq=True).encode()
        status = []
        environ = {
            'REQUEST_METHOD': 'POST' if params else 'GET',
            'PATH_INFO': path,
            'QUERY_STRING': '',
            'SERVER_NAME': 'localhost',
            'SERVER_PORT': '80',
            'SERVER_PROTOCOL': 'HTTP/1.1',
            'CONTENT_TYPE': 'application/x-www-form-urlencoded',
            'CONTENT_LENGTH': str(len(body)),
            'wsgi.input': io.BytesIO(body),
            'wsgi.errors': io.StringIO(),
            'wsgi.url_scheme': 'http',
        }
        chunks = bottle.default_app()(
            environ, lambda line, headers, exc_info=None: status.append(line))
        return int(status[0].split()[0]), b''.join(chunks).decode('utf-8')

    return send


class TestDecode:
    def test_the_output_is_returned_for_every_input(self, call):
        status, body = call('/api/decode', model_name='<b>en-ja</b>', input=['one', 'two'])
        result = json.loads(body)
        assert status == 200
        assert result['output'] == ['ONE', 'TWO']
        assert [rec['len_input'] for rec in result['data']] == [3, 3]

    @pytest.mark.parametrize('params, message', [
        ({'input': 'one'}, 'model_name'),
        ({'model_name': '<b>en-ja</b>'}, 'input'),
        ({'model_name': 'missing', 'input': 'one'}, 'Unknown model name'),
        ({'model_name': '<b>en-ja</b>', 'input': 'x' * 13}, 'max_length: 12'),
        # 0.1.0 では変換の失敗が捕まらず、HTML のエラーページが返っていた
        ({'model_name': '<b>en-ja</b>', 'input': 'one', 'timeout': 'abc'}, 'timeout'),
    ])
    def test_every_error_is_reported_as_json(self, call, params, message):
        status, body = call('/api/decode', **params)
        assert status == 500
        assert message in json.loads(body)['error']['message']


class TestPage:
    def test_the_length_limit_follows_the_option(self, call):
        '''0.1.0 always showed 500, whatever --max-length said

        0.1.0 の画面は --max-length によらず 500 と表示していた。
        '''
        _status, body = call('/')
        assert 'data-max-length="12"' in body

    def test_model_names_are_escaped(self, call):
        _status, body = call('/')
        assert '<b>en-ja</b>' not in body
        assert '&lt;b&gt;en-ja&lt;/b&gt;' in body

    def test_nothing_is_loaded_from_another_host(self, call):
        '''The page has to work on a closed network

        閉じたネットワークでも動くこと。
        '''
        _status, body = call('/')
        assert not re.search(r'(?:src|href)\s*=|@import|https?://', body)


class TestModelMapping:
    def test_only_the_first_equal_sign_separates(self):
        assert serve_seq2seq.parse_model_mapping('a=dir/lr=0.1') == ('a', 'dir/lr=0.1')

    def test_the_home_directory_is_expanded(self):
        '''The shell leaves the tilde in "name=~/path" alone

        "名前=~/パス" の "~" はシェルが展開しない。
        '''
        _name, path = serve_seq2seq.parse_model_mapping('a=~/model')
        assert path == os.path.join(os.path.expanduser('~'), 'model')

    @pytest.mark.parametrize('keyval', ['model', '=path', 'name='])
    def test_an_incomplete_pair_is_rejected(self, keyval):
        with pytest.raises(ValueError, match='name=path'):
            serve_seq2seq.parse_model_mapping(keyval)


@pytest.mark.parametrize('command', ['serve_seq2seq', 'run_tokenizer', 'train_seq2seq'])
def test_the_usage_line_shows_the_command(command):
    '''The usage line has to be something that can be typed

    使い方の行には、説明文ではなく実行するコマンド名が出ること。
    '''
    code = (f'import sys; sys.argv = ["the-command", "--help"];'
            f'from lpu_nn.commands.{command} import main; main()')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.startswith('usage: the-command ')
