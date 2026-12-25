# LPU-NN

![test](https://github.com/akivajp/lpu-nn/actions/workflows/test.yml/badge.svg)
![version](https://img.shields.io/pypi/v/lpu-nn.svg)
![python](https://img.shields.io/pypi/pyversions/lpu-nn.svg)
![license](https://img.shields.io/pypi/l/lpu-nn.svg)

[LPU](https://github.com/akivajp/lpu) を土台にした、PyTorch による
ニューラル言語処理モデルのパッケージです。

English version is available in [README.md](README.md).

## 現状

2019〜2020 年に既存論文の再現や手法の検証のために書いた非公開の研究コードを、
公開できる形に整備し直しています。移植と現行環境への対応は段階的に進めて
おり、API はまだ安定していません。

PyTorch 2.x で、次の機能が学習から推論まで一通り動作します。

- 系列変換モデルの学習 (`lpu-nn-train-seq2seq`)
- ビームサーチによるデコード (`lpu-nn-run-seq2seq`)
- 系列マッチングとランキング (`lpu-nn-train-match-ranker`,
  `lpu-nn-run-match-ranker`)。RE2 と Compare-Aggregate の 2 方式に対応
- BERT の事前学習 (`lpu-nn-train-bert`) と、分類
  (`lpu-nn-train-bert-classifier`)・ペアランキング
  (`lpu-nn-train-bert-ranker`) へのファインチューニング
- 系列タギング (`lpu-nn-train-tagger`)。BiLSTM / Transformer / BERT の
  エンコーダと、線形 / CRF のデコーダに対応
- 文字言語モデル (`lpu-nn-train-embedding`)、トークナイザコマンド
  (`lpu-nn-run-tokenizer`)、学習済み系列変換モデルの HTTP サーバ
  (`lpu-nn-serve-seq2seq`)

元のコードはすべて移植済みです。

## 動作要件

- Python 3.10 以降 (3.15 では、対応している PyTorch 2.16 などが必要)
- PyTorch 2.4 以降 (学習には CUDA ビルドを推奨)

## インストール

```shell
$ pip install lpu-nn
```

`master` の最新版を使う場合:

```shell
$ pip install 'lpu-nn @ git+https://github.com/akivajp/lpu-nn.git'
```

開発用:

```shell
$ uv sync
$ uv run pytest
```

学習曲線のグラフは、`plot` エクストラをインストールしている場合だけ出力します。

```shell
$ pip install 'lpu-nn[plot]'
```

## 使い方

学習コマンドは作業ディレクトリと学習コーパスを受け取ります。コーパスは
TSV ファイル (原言語と目的言語の 2 列)、または列ごとに分けたファイル群の
いずれでも構いません。

```shell
$ lpu-nn-train-seq2seq workdir train.tsv --dev-files dev.tsv --test-files test.tsv --gpu 0
```

SentencePiece のトークナイザを学習してデータセットを構築し、いずれかの指標が
最良値を更新するたびに、その指標のチェックポイントのディレクトリ
(`record.best_dev_loss`, `record.best_dev_bleu` など) を書き出します。
各ディレクトリには、モデル、オプティマイザの状態、設定、スコアが入ります。

デコードは標準入力から読み、標準出力へ書き出します。

```shell
$ lpu-nn-run-seq2seq workdir/record.best_dev_loss --gpu 0 < test.txt > hyp.txt
```

### 系列マッチングとランキング

マッチングランカーは、2 つの系列の組にスコアを付けます。コーパスは、
2 つの系列と目標スコアの 3 列からなる TSV ファイルです。

```shell
$ lpu-nn-train-match-ranker workdir match-train.tsv --dev-files match-dev.tsv --gpu 0
```

`--match-pooler-type` でモデル構造を選びます。`re2`
([Yang+ 2019](https://aclanthology.org/P19-1465/)) または
`compare-aggregate` ([Wang & Jiang 2017](https://arxiv.org/abs/1611.01747))
です。`--loss-method` では目標値の使い方を選びます。`point` はスコアの回帰、
`pair` はペアワイズのランキング損失、`classify` はラベル分布です。
チェックポイントはランキング指標ごとに
(`record.best_dev_mrr`, `record.best_dev_map` など) 書き出されます。

採点は標準入力から 1 行 1 組で読み込みます。

```shell
$ lpu-nn-run-match-ranker workdir/record.best_dev_mrr --gpu 0 < pairs.tsv
```

`--evaluate` を付けると、代わりに正解付きコーパスに対する MRR・MAP・
再現率@k を報告します。`--replies` を付けると、クエリごとに候補ファイル全体を
順位付けします。

### BERT

事前学習は文ペアの TSV ファイルを受け取り、マスク言語モデルと
次文予測を同時に学習します。

```shell
$ lpu-nn-train-bert workdir train.tsv --dev-files dev.tsv --gpu 0
```

`--universal` を指定すると、層の数を固定した構成の代わりに Universal
Transformer (ステップ数を適応的に決め、ponder cost を加える) を使います。`--num-token-types 2`
を指定すると、ペアの左右を区別するセグメント埋め込みが有効になります。

ファインチューニングは事前学習済みチェックポイントから始めます。
分類器は「文 + ラベル」、ランカーは「文ペア」の TSV を受け取ります。

```shell
$ lpu-nn-train-bert-classifier workdir class-train.tsv --dev-files class-dev.tsv \
    --pre-trained-model bert-workdir/record.best_dev_loss \
    --sentencepiece bert-workdir/sp.model --gpu 0
$ lpu-nn-run-bert-classifier workdir/record.best_dev_acc < sentences.txt
```

`--pre-trained-model` を使うときは、`--sentencepiece` も必ず指定します。
トークナイザは作業ディレクトリごとに学習しますが、ファインチューニングは
事前学習済みの埋め込みを引き継ぐため、両者の語彙が一致している必要が
あります。一致しない場合は、読み込めないチェックポイントを作らないように、
学習を始めずエラーで終了します。

採点コマンドは、入力 1 行につき 1 行で予測ラベルを書き出します。空行には
空行を、分類に失敗した行には `<err>` を出力します。`--ranking` を付けると
`文<TAB>ラベル` を読み込み、既知のラベル全体を順位付けしたときの MRR と
適合率@k を報告します。ペアランカー用の `lpu-nn-run-bert-ranker` は
`文1|||文2` を読んでスコアを 1 行 1 件で出力し、`--replies` を付けると
クエリごとに候補ファイル全体を順位付けします。

### 系列タギング

タガーは「文 + トークンごとのタグ」の TSV ファイルを受け取ります。
タグは BIO 方式 (`O`, `B-ラベル`, `I-ラベル`) です。

```shell
$ lpu-nn-train-tagger workdir tag-train.tsv --dev-files tag-dev.tsv --gpu 0
```

`--encoder-type` で `lstm` (既定で双方向)・`transformer`・`bert` を、
`--decoder-type` で `linear`・`crf` を選びます。`bert` を使う場合は、
他のファインチューニングコマンドと同様に `--pre-trained-model` と
`--sentencepiece` を指定します。評価のたびにタグ付けした開発セットを
`record.latest/pred_dev.txt` へ書き出し、固有表現の適合率・再現率・F1 を、
ラベルの一致も求める場合と境界だけを見る場合の 2 通りで報告します。

### 学習の再開

`--resume latest` で、作業ディレクトリのチェックポイントから学習を再開
します。保存時の設定でモデルを組み直してから重みを読み込むため、
構造を決める設定 (`--embed-size`, `--hidden-size`, `--num-layers` など) には
チェックポイントの値を使います。異なる値を指定してもエラーにはならず、
無視した指定を表示します。

それ以外の設定はコマンドラインの指定に従うため、学習を続ける際に変更
できます。コーパス、`--num-epochs`、`--batch-size`、`--optimizer`、
`--learning-rate`、`--dropout-ratio` などが該当します。

```shell
$ lpu-nn-train-seq2seq workdir more-data.tsv --resume latest \
    --num-epochs 20 --batch-size 64 --optimizer adam
```

再開時に別のコーパスを渡すと、サンプルごとの学習の記録も含めて、
チェックポイントのコーパスを置き換えます。渡さない場合や同じコーパスの
場合は、どちらも引き継ぎます。語彙と分類のラベルは、最初の学習のものを
使い続けます。

`--override-model-params` を付けると、構造を決める設定も変更できます。
`--max-length` を大きくするなど、安全に変更できる場合に使ってください。
重みの形状が変わる変更では読み込みに失敗し、その旨を表示します。

なお、`--num-epochs` が学習済みのエポック数以下のまま再開すると、実行する
エポックが残っていないため何も行わず、チェックポイントも書き出しません。

### 終了コード

学習のコマンドの終了コードは次のとおりです。

| 終了コード | 意味 |
|---|---|
| 0 | 学習を終えた。再開したが残りのエポックが無い場合と、学習するデータが残っていない場合も含む |
| 1 | エラーで学習が止まった、または始められなかった (同じ作業ディレクトリで別のプロセスが学習している場合など) |
| 2 | コマンドラインの指定に誤りがある |
| 130 | Ctrl+C で止めた |

エラーで止まった場合、完了したエポックがあれば `record.latest` に最後の
ものが残っているので、`--resume latest` でそこから再開できます。Ctrl+C の
場合はその時点のモデルも保存し、再開すると中断したエポックを
やり直します。

評価中のエラーと、GPU のメモリに収まらなかったバッチは、ログに記録する
だけで学習を続け、終了コードにも影響しません。学習が失敗しても後の処理を
続けたいスクリプトでは、`lpu-nn-train-seq2seq ... || true` のように
書いてください。

### 言語モデルとトークナイザ

言語モデルは 1 行 1 文のプレーンテキストで学習し、両方向の次トークンを
予測します。

```shell
$ lpu-nn-train-embedding workdir corpus.txt --dev-files dev.txt --gpu 0
```

`lpu-nn-run-tokenizer` は、これらのコマンドが学習した SentencePiece
モデルを標準入力に適用します。

```shell
$ lpu-nn-run-tokenizer workdir/sp.model < text.txt
$ lpu-nn-run-tokenizer workdir/sp.model --format id < text.txt
```

### 系列変換モデルのサーバ

```shell
$ pip install 'lpu-nn[serve]'
$ lpu-nn-serve-seq2seq ja-en=workdir/record.best_dev_bleu --port 8000
```

`GET /` は動作確認用のページ、`/api/models` は登録したモデル名、
`/api/decode` はデコード結果を JSON で返します。`名前=パス` の組を複数
指定すれば、同時に複数のモデルを提供できます。動作確認用のページは外部の
サーバから何も読み込まないため、閉じたネットワークでも使えます。

`--host` を指定しない限り、`127.0.0.1` だけで待ち受けます。bottle の
デバッグモードは、例外の内容をクライアントに返してしまうため使いません。

いずれのコマンドも `--help` で全オプションを確認できます。

## 構成

| モジュール | 内容 |
| --- | --- |
| `lpu_nn.common` | 学習ループ、データセット、語彙、損失関数と評価指標 |
| `lpu_nn.modeling` | Transformer, Universal Transformer, LSTM, 注意機構, 埋め込み, RE2, Compare-Aggregate, BERT, CRF |
| `lpu_nn.optimizers` | AdaBound, LAMB と、学習で使う torch のオプティマイザ |
| `lpu_nn.commands` | コマンドラインのエントリポイント |

設定・ロギング・進捗表示・ファイル操作には `lpu` の機能を使っており、
このパッケージでは重複して実装していません。

## ライセンス

MIT。ただし、同梱しているサードパーティのオプティマイザは除きます。
[LICENSE](LICENSE) と [licenses/NOTICE.md](licenses/NOTICE.md) を参照。
