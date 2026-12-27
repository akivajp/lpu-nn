'''Tests for the exit status of the training commands

学習コマンドの終了コードのテスト。

エラーで止まった学習が終了コード 0 で終わると、スクリプトやジョブ
スケジューラーからは成功に見え、失敗に気づけない。
'''

import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, 'tests', 'data')

ARGS = [
    '--num-epochs', '2', '--batch-size', '32', '--vocab-size', '100',
    '--embed-size', '32', '--hidden-size', '32', '--num-heads', '4', '--gpu', '-1',
]

# 指定したエポック数だけ普通に学習した後、次のバッチで例外を起こす
SCRIPT = '''
import sys
from lpu_nn.commands import {module} as command
from lpu_nn.common import training

Trainer = command.{trainer}
original = Trainer.feed_one_batch

def feed_one_batch(self, *args, **kwargs):
    if self.config.data.log.epoch > {epochs}:
        raise {error}
    return original(self, *args, **kwargs)

Trainer.feed_one_batch = feed_one_batch
command.main()
'''

COMMANDS = [
    ('train_seq2seq', 'Seq2SeqTrainer', 'train.tsv'),
    ('train_match_ranker', 'RankerTrainer', 'match-train.tsv'),
    ('train_bert', 'BertTrainer', 'train.tsv'),
    ('train_bert_classifier', 'BertClassifierTrainer', 'class-train.tsv'),
    ('train_bert_ranker', 'BertRankerTrainer', 'match-train.tsv'),
    ('train_tagger', 'TaggerTrainer', 'tag-train.tsv'),
    ('train_embedding', 'EmbeddingTrainer', 'train.tsv'),
]


def run(workdir, error, command=COMMANDS[0], epochs=0):
    '''Train, raising the given error once the given epochs are done

    指定したエポック数を終えた後に、指定の例外を起こして学習する。
    '''
    module, trainer, corpus = command
    script = SCRIPT.format(module=module, trainer=trainer, error=error, epochs=epochs)
    return subprocess.run(
        [sys.executable, '-c', script, str(workdir), os.path.join(DATA, corpus), *ARGS],
        capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=REPO_ROOT)


@pytest.mark.parametrize('command', COMMANDS, ids=[c[0] for c in COMMANDS])
def test_an_error_in_the_training_is_reported(tmp_path, command):
    result = run(tmp_path / 'work', 'RuntimeError("broken on purpose")', command)
    assert 'broken on purpose' in result.stderr
    assert result.returncode == 1, result.stderr[-2000:]


def test_the_finished_epochs_are_kept_after_an_error(tmp_path):
    result = run(tmp_path / 'work', 'RuntimeError("broken on purpose")', epochs=1)
    assert result.returncode == 1, result.stderr[-2000:]
    assert (tmp_path / 'work' / 'record.latest' / 'model.pt').is_file()


def test_an_interruption_is_told_apart_and_saves_the_model(tmp_path):
    result = run(tmp_path / 'work', 'KeyboardInterrupt')
    assert result.returncode == 130, result.stderr[-2000:]
    assert (tmp_path / 'work' / 'record.latest' / 'model.pt').is_file()


def test_a_training_that_cannot_start_is_reported(tmp_path):
    # このテスト自身のプロセスが、同じ場所で学習していることにする
    pidpath = tmp_path / 'work' / 'record.tmp' / 'training.pid'
    pidpath.parent.mkdir(parents=True)
    pidpath.write_text(str(os.getpid()))
    result = run(tmp_path / 'work', 'RuntimeError')
    assert 'is running' in result.stderr
    assert result.returncode == 1


def test_a_finished_training_succeeds(tmp_path):
    result = run(tmp_path / 'work', 'RuntimeError', epochs=2)
    assert result.returncode == 0, result.stderr[-2000:]
