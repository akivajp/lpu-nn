'''Tests for the BERT commands and the vocabulary pieces they need

BERT のコマンドと、それが必要とする語彙まわりのテスト。

このまとまりは共有側の変更 (基底 Trainer の署名、self.vocab の廃止、
モジュール分割) に追従しておらず、引数パーサの構築すらできなかった。
ここでは「基底と署名が一致していること」「特殊記号が語彙に入ること」
を固定する。実際の学習が通ることは CI のスモークテストが担保する。
'''

import inspect
import io
import sys
from types import SimpleNamespace

import pytest
import torch

from lpu_nn.commands import (
    run_bert_classifier,
    run_bert_ranker,
    run_match_ranker,
    train_bert,
    train_bert_classifier,
    train_bert_ranker,
)
from lpu_nn.common import training
from lpu_nn.common.files import tolerate_malformed_stdin
from lpu_nn.common.tokenizer import train_tokenizer


def make_trainer():
    '''A trainer that can actually be constructed

    基底の Trainer は specific = None のため単体では構築できない。
    ラベルを扱う具象トレーナーを使う。
    '''
    return train_bert_classifier.BertClassifierTrainer(None)

TRAINERS = [
    train_bert.BertTrainer,
    train_bert_classifier.BertClassifierTrainer,
    train_bert_ranker.BertRankerTrainer,
]
TRAINER_IDS = [cls.__name__ for cls in TRAINERS]


class TestTrainerSignatures:
    '''Overrides must accept everything the base trainer passes

    基底の訓練ループが渡す引数を、上書き側が受け取れること。
    署名がずれると実行時に TypeError となり、その例外は
    ループ側の except に飲まれて「静かに何も学習しない」状態になる。
    '''

    @pytest.mark.parametrize('trainer', TRAINERS, ids=TRAINER_IDS)
    def test_feed_one_batch_accepts_the_data_frame(self, trainer):
        # 基底は df= を渡す。受け取れないと 1 バッチも学習できない
        params = inspect.signature(trainer.feed_one_batch).parameters
        assert 'df' in params

    @pytest.mark.parametrize('trainer', TRAINERS, ids=TRAINER_IDS)
    def test_feed_one_batch_matches_the_base_parameters(self, trainer):
        base = set(inspect.signature(training.Trainer.feed_one_batch).parameters)
        assert base <= set(inspect.signature(trainer.feed_one_batch).parameters)

    @pytest.mark.parametrize('trainer', TRAINERS, ids=TRAINER_IDS)
    def test_evaluate_matches_the_base_parameters(self, trainer):
        # 基底は feed_batches / report も渡す
        base = set(inspect.signature(training.Trainer.evaluate).parameters)
        assert base <= set(inspect.signature(trainer.evaluate).parameters)

    @pytest.mark.parametrize('trainer', TRAINERS, ids=TRAINER_IDS)
    def test_the_trainer_can_be_constructed_with_arguments(self, trainer):
        '''main() builds the trainer as Trainer(args)

        0.1.0.dev0 は args を取らない __init__ を上書きしており、
        main() からの構築が TypeError になっていた。
        '''
        assert trainer(None) is not None


class TestParsers:
    '''Every command must be able to build its argument parser

    引数パーサが構築できること。別名が衝突すると、コマンドは
    --help すら出せずに argparse.ArgumentError で落ちる。
    '''

    @pytest.mark.parametrize('trainer, name', [
        (train_bert.BertTrainer, 'BERT'),
        (train_bert_classifier.BertClassifierTrainer, 'BERT Classifier'),
        (train_bert_ranker.BertRankerTrainer, 'BERT Ranker'),
    ], ids=TRAINER_IDS)
    def test_the_parser_is_built_without_a_conflict(self, trainer, name):
        assert trainer.create_parser(name) is not None

    @pytest.mark.parametrize('trainer, name', [
        (train_bert.BertTrainer, 'BERT'),
        (train_bert_classifier.BertClassifierTrainer, 'BERT Classifier'),
        (train_bert_ranker.BertRankerTrainer, 'BERT Ranker'),
    ], ids=TRAINER_IDS)
    def test_the_parser_accepts_model_specific_defaults(self, trainer, name):
        '''main() rebuilds the parser with the defaults to print --help

        0.1.0.dev0 はファインチューニングの 2 コマンドだけ
        staticmethod のままで default を受け取らず、--help が
        TypeError で落ちていた (通常の学習は 1 引数の呼び出しなので
        影響を受けず、失敗が見えにくかった)。
        '''
        parser = trainer.create_parser(name, trainer.default)
        assert parser['main'].format_help()

    @pytest.mark.parametrize('trainer', [
        train_bert_classifier.BertClassifierTrainer,
        train_bert_ranker.BertRankerTrainer,
    ], ids=['classifier', 'ranker'])
    def test_the_fine_tuning_flag_does_not_shadow_the_preset_flag(self, trainer):
        '''--pre and -P already belong to --preset on the base parser

        0.1.0.dev0 は --pre / -P を --pre-trained-model の別名にしており、
        基底の --preset と衝突してパーサ構築時に落ちていた。
        '''
        parser = trainer.create_parser('x')
        # dest -> 別名一覧。同じ別名を 2 つの引数が持つと argparse が落ちる
        # parser['main'] は ArgumentParser 本体、他は引数グループ
        options = {}
        for group in parser.values():
            group_actions = getattr(group, '_group_actions', None)
            if group_actions is None:
                group_actions = group._actions
            for action in group_actions:
                options[action.dest] = action.option_strings
        assert '--pre-trained-model' in options['pre_trained_model']
        # --pre と -P は基底の --preset のもの。取り合ってはならない
        assert '--pre' not in options['pre_trained_model']
        assert '-P' not in options['pre_trained_model']
        assert '-P' in options['preset']


class TestLoggerTargets:
    '''The scorers must target the packages they actually log from

    採点コマンドが、実際にログを出すパッケージを対象にしていること。
    '''

    @pytest.mark.parametrize('module', [run_bert_classifier, run_bert_ranker],
                             ids=['classifier', 'ranker'])
    def test_the_scorer_targets_the_ported_package_names(self, module):
        source = inspect.getsource(module.main)
        assert "'lpu_nn'" in source
        assert "'lpu'" in source

    @pytest.mark.parametrize('module', [run_bert_classifier, run_bert_ranker],
                             ids=['classifier', 'ranker'])
    def test_the_logging_config_is_used_as_a_context_manager(self, module):
        '''Assigning using_config() never applies it

        0.1.0.dev0 は using_config() の戻り値を変数に代入するだけで、
        設定が一度も適用されなかった (--debug が効かなかった)。
        '''
        source = inspect.getsource(module.main)
        assert 'with logging.using_config(' in source

    @pytest.mark.parametrize('module', [run_bert_classifier, run_bert_ranker],
                             ids=['classifier', 'ranker'])
    def test_no_chainer_leftover_remains_in_the_scoring_path(self, module):
        '''xp and F were chainer names that no longer exist

        xp (chainer の配列モジュール) と F (chainer.functions) は
        移植後も残っており、採点経路は必ず NameError になっていた。
        '''
        # コメントとして残された旧実装は移植の経緯を示すため残してある。
        # ここで確かめたいのは、実行されるコードに残っていないこと
        live = '\n'.join(line for line in inspect.getsource(module).splitlines()
                         if not line.lstrip().startswith('#'))
        assert 'xp = model.xp' not in live
        assert 'F.argmax' not in live
        assert 'F.pad_sequence' not in live
        assert 'sent2idvec' not in live


class TestSaveLabels:
    def test_saved_labels_round_trip_through_load(self, tmp_path):
        '''save_labels must write what load_labels reads

        load_labels はラベルを文字列として保持するよう変更されたのに、
        save_labels だけが対の vocab.decode を呼んでおり、
        しかも self.vocab 自体が廃止されていた。
        '''
        trainer = make_trainer()
        source = tmp_path / 'labels-in.txt'
        source.write_text('long\nshort\n', encoding='utf-8')
        trainer.load_labels(str(source))
        saved = tmp_path / 'labels-out.txt'
        trainer.save_labels(str(saved))
        written = saved.read_text(encoding='utf-8').split()
        # <unk> が先頭に入り、以降は読み込んだ順で並ぶ
        assert written == ['<unk>', 'long', 'short']

    def test_reloading_the_saved_file_gives_the_same_mapping(self, tmp_path):
        trainer = make_trainer()
        source = tmp_path / 'labels.txt'
        source.write_text('long\nshort\n', encoding='utf-8')
        trainer.load_labels(str(source))
        before = dict(trainer.label2id)
        saved = tmp_path / 'saved.txt'
        trainer.save_labels(str(saved))
        again = make_trainer()
        again.load_labels(str(saved))
        # <unk> は load_labels 自身が先頭に足すため重複しないこと
        assert again.labels == trainer.labels
        assert dict(again.label2id) == before


class TestUserDefinedSymbols:
    '''BERT needs <cls> / <sep> / <mask> in the SentencePiece vocabulary

    BERT はコーパスに現れない記号を語彙に必要とする。
    SentencePiece に登録しないと piece_to_id() が unk を返し、
    Vocabulary.set_symbols が ValueError を送出して学習を開始できない。
    '''

    @pytest.fixture
    def corpus(self, tmp_path):
        path = tmp_path / 'corpus.txt'
        with open(path, 'w', encoding='utf-8', newline='\n') as fobj:
            for i in range(200):
                fobj.write(f'the cat sat on the mat number {i % 20}\n')
        return str(path)

    def test_the_symbols_are_registered_in_the_model(self, corpus, tmp_path):
        import sentencepiece as spm

        prefix = str(tmp_path / 'sp')
        train_tokenizer(prefix, corpus, vocab_size=60,
                        user_defined_symbols=['<cls>', '<sep>', '<mask>'])
        sp = spm.SentencePieceProcessor()
        sp.load(prefix + '.model')
        for symbol in ('<cls>', '<sep>', '<mask>'):
            # unk に落ちず、固有の ID を持つこと
            assert sp.piece_to_id(symbol) != sp.unk_id()

    def test_without_the_symbols_they_fall_back_to_unk(self, corpus, tmp_path):
        import sentencepiece as spm

        prefix = str(tmp_path / 'sp')
        train_tokenizer(prefix, corpus, vocab_size=60)
        sp = spm.SentencePieceProcessor()
        sp.load(prefix + '.model')
        # 指定しなければ未知語になる (これが移植時の失敗原因だった)
        assert sp.piece_to_id('<cls>') == sp.unk_id()

    def test_a_symbol_containing_a_comma_is_rejected(self, corpus, tmp_path):
        # SentencePiece の引数はカンマ区切りのため分割できない
        prefix = str(tmp_path / 'sp')
        with pytest.raises(ValueError, match='comma'):
            train_tokenizer(prefix, corpus, vocab_size=60,
                            user_defined_symbols=['<a,b>'])


class TestPreTrainedVocabularyGuard:
    """Fine-tuning must refuse a pre-trained model with another vocabulary

    ファインチューニングは、語彙の異なる事前学習モデルを拒むこと。

    mod_bert をまるごと差し替えるため、語彙が違うと埋め込みの形と
    設定上の語彙サイズが食い違い、書き出したチェックポイントを
    読み直せなくなる。作業ディレクトリごとにトークナイザを学習するので、
    --sentencepiece を指定しない限りまず一致しない。
    """

    @pytest.mark.parametrize('module, attr', [
        ('train_bert_classifier', 'BertClassifierTrainer'),
        ('train_bert_ranker', 'BertRankerTrainer'),
    ])
    def test_the_guard_is_present_and_names_the_remedy(self, module, attr):
        import importlib

        trainer = getattr(importlib.import_module(f'lpu_nn.commands.{module}'), attr)
        source = inspect.getsource(trainer.setup_model)
        assert 'vocab_size' in source
        # 対処方法を利用者に示すこと
        assert '--sentencepiece' in source


class TestLoadLabelsForScorer:
    def test_the_label_file_is_found_beside_the_checkpoint(self, tmp_path):
        '''labels.txt lives in the work directory, not in the record

        labels.txt はチェックポイントの中ではなく作業ディレクトリ直下に
        書かれるため、チェックポイントの親も探索すること。
        '''
        workdir = tmp_path / 'work'
        record = workdir / 'record.best'
        record.mkdir(parents=True)
        (workdir / 'labels.txt').write_text('long\nshort\n', encoding='utf-8')
        trainer = make_trainer()
        run_bert_classifier.load_labels_for(trainer, str(record))
        assert trainer.labels == ['<unk>', 'long', 'short']

    def test_a_missing_label_file_is_reported(self, tmp_path):
        trainer = make_trainer()
        with pytest.raises(RuntimeError, match='not found labels file'):
            run_bert_classifier.load_labels_for(trainer, str(tmp_path))


class TestScorerInput:
    """The scorer feeds the model what the training feeds it

    推論時も、学習時と同じ形の入力をモデルへ渡す。
    """

    def test_the_scorer_builds_the_input_of_the_training(self):
        # <cls> を付けないと、プーリングが読む先頭が文の最初の語になる
        class Model:
            def __init__(self):
                self.calls = []

            def prepare_input(self, seq):
                ids = (9, *map(len, seq.split()))
                return {'x': ids, 'segment_info': (1,) * len(ids)}

            def prepare_batch(self, seq):
                return list(seq)

            def __call__(self, x, segment_info=None):
                self.calls.append((x, segment_info))
                return x

        model = Model()
        run_bert_classifier.predict(model, ['a bb', 'ccc'])
        assert model.calls == [([(9, 1, 2), (9, 3)], [(1, 1, 1), (1, 1)])]


class TestMalformedStdin:
    @pytest.mark.parametrize('encoding', ['utf-8', 'cp932'])
    def test_a_malformed_byte_does_not_stop_the_input(self, monkeypatch, encoding):
        stdin = io.TextIOWrapper(io.BytesIO(b'one\n\xff\ntwo\n'), encoding=encoding)
        monkeypatch.setattr(sys, 'stdin', stdin)
        tolerate_malformed_stdin()
        lines = list(sys.stdin)
        assert (lines[0], lines[2]) == ('one\n', 'two\n')

    def test_a_replaced_stdin_is_left_alone(self, monkeypatch):
        monkeypatch.setattr(sys, 'stdin', io.StringIO('one\n'))
        tolerate_malformed_stdin()
        assert list(sys.stdin) == ['one\n']


class StubScorer:
    """Scores a pair, or a sentence, by its number of words

    語数を得点とする代用モデル。'bad' を含む入力は採点に失敗する。
    """

    def prepare_input(self, *sentences):
        ids = tuple(' '.join(sentences).split())
        return {'x': ids, 'segment_info': ids}

    def prepare_batch(self, *args):
        return list(args[-1])

    def __call__(self, x, segment_info=None):
        if any('bad' in ids for ids in x):
            raise ValueError('bad input')
        return torch.tensor([float(len(ids)) for ids in x])

    def score(self, queries, replies):
        return self([f'{q} {r}'.split() for q, r in zip(queries, replies, strict=True)])


class StubClassifier(StubScorer):
    """Tells the sentences of one word from the longer ones"""

    def __call__(self, x, segment_info=None):
        return torch.stack([torch.tensor([2.0, n]) for n in super().__call__(x)])


class TestOneOutputLinePerInputLine:
    """The outputs stay aligned with the inputs

    出力の行が、入力の行と対応し続けること。以前は、空行で残りの入力を
    黙って捨てるか、空行の分だけ出力が詰まっていた。
    """

    @staticmethod
    def run(monkeypatch, capsys, function, module, trainer_name, model, text,
            batch_size, **options):
        class Trainer:
            labels = ('short', 'long')

            def load_status(self, path):
                self.model = model
                return self

        monkeypatch.setattr(module, trainer_name, Trainer)
        monkeypatch.setattr(sys, 'stdin', io.StringIO(text))
        function(SimpleNamespace(model='model', gpu=-1, batch_size=batch_size,
                                 **options))
        return capsys.readouterr().out.splitlines()

    @pytest.mark.parametrize('batch_size', [1, 2, 3, 100])
    def test_the_classifier(self, monkeypatch, capsys, batch_size):
        monkeypatch.setattr(run_bert_classifier, 'load_labels_for', lambda *args: None)
        lines = self.run(
            monkeypatch, capsys, run_bert_classifier.run_classifier,
            run_bert_classifier.train_bert_classifier, 'BertClassifierTrainer',
            StubClassifier(), 'a\n\na b c\n\n\na', batch_size, ranking=False)
        assert lines == ['short', '', 'long', '', '', 'short']

    @pytest.mark.parametrize('batch_size', [1, 2, 3, 100])
    def test_the_bert_ranker(self, monkeypatch, capsys, batch_size):
        lines = self.run(
            monkeypatch, capsys, run_bert_ranker.run_ranker,
            run_bert_ranker.train_bert_ranker, 'BertRankerTrainer',
            StubScorer(), 'a ||| b\n\n\nno separator\na b ||| c\n', batch_size,
            replies=None)
        assert lines == ['2.0', '', '', '<err>', '3.0']

    @pytest.mark.parametrize('batch_size', [1, 2, 3, 100])
    def test_the_match_ranker(self, monkeypatch, capsys, batch_size):
        lines = self.run(
            monkeypatch, capsys, run_match_ranker.eval_ranker,
            run_match_ranker.train_match_ranker, 'RankerTrainer',
            StubScorer(), 'a\tb\n\n\na b\tc\n', batch_size,
            replies=None, evaluate=None)
        assert lines == ['2.0', '', '', '3.0']

    def test_a_failed_batch_reports_every_line(self, monkeypatch, capsys):
        lines = self.run(
            monkeypatch, capsys, run_bert_ranker.run_ranker,
            run_bert_ranker.train_bert_ranker, 'BertRankerTrainer',
            StubScorer(), 'a ||| b\nbad ||| c\na ||| b\n', 2, replies=None)
        assert lines == ['<err>', '<err>', '2.0']

    def test_a_malformed_query_does_not_end_the_ranking(self, monkeypatch, capsys, tmp_path):
        # 以前は、最初の誤った行で評価を打ち切り、そこまでの指標を出していた
        replies = tmp_path / 'replies.txt'
        replies.write_text('x\ny z\n', encoding='utf-8')
        ranks = []
        monkeypatch.setattr(run_bert_ranker.ranking, 'calc_mean_reciprocal_rank',
                            lambda given: ranks.extend(given) or 0.0)
        self.run(
            monkeypatch, capsys, run_bert_ranker.run_ranker,
            run_bert_ranker.train_bert_ranker, 'BertRankerTrainer',
            StubScorer(), 'q ||| y z\n\nno separator\nq ||| x\n', 1,
            replies=str(replies))
        assert ranks == [1, 2]
