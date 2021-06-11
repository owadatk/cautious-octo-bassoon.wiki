# 深層学習Day3

## 再帰型NNの概念
### 要点のまとめ
* RNNとは時系列データに対応可能なNNである
* RNNの全体像
    * 数学的記述　![image](https://user-images.githubusercontent.com/41984171/121664694-b3080900-cae2-11eb-8ab8-eba1287fe4b0.png)
 
    * コード　![image](https://user-images.githubusercontent.com/41984171/121664752-c74c0600-cae2-11eb-8091-b410437988fc.png)
![image](https://user-images.githubusercontent.com/41984171/121664825-d9c63f80-cae2-11eb-93a3-def358daa927.png)
    
    * RNNの特徴：再帰構造
* BPTT（Back Propagation Through Time）誤差逆伝播の一種
    * 数学的記述　![image](https://user-images.githubusercontent.com/41984171/121670787-ca49f500-cae8-11eb-8213-4aeeea751681.png)

    * コード　![image](https://user-images.githubusercontent.com/41984171/121670903-e6e62d00-cae8-11eb-88ee-848284096265.png)
    * 連鎖律が長いのでdeltaを導入して簡略化。Tは転置ではなくて、時間を表す

    * 数学的記述2　![image](https://user-images.githubusercontent.com/41984171/121672312-9cfe4680-caea-11eb-83fa-1388e1c5f778.png)

    * コード2　![image](https://user-images.githubusercontent.com/41984171/121672348-a7b8db80-caea-11eb-94f5-5017f1dc63c6.png)
![image](https://user-images.githubusercontent.com/41984171/121672395-b606f780-caea-11eb-8451-b55fcff5a714.png)

    * 数学的記述3 ![image](https://user-images.githubusercontent.com/41984171/121673036-74c31780-caeb-11eb-909e-30e15c5f6ec0.png)

    * 数学的記述4　![image](https://user-images.githubusercontent.com/41984171/121674365-ed76a380-caec-11eb-9848-97dd3374096a.png)

    * コード　![image](https://user-images.githubusercontent.com/41984171/121674420-00897380-caed-11eb-899e-682aebd42ef9.png)

    * BPTTの全体像　![image](https://user-images.githubusercontent.com/41984171/121680269-4e55aa00-caf4-11eb-975f-d921a31199b9.png)

### 実装演習
* バイナリ加算　![image](https://user-images.githubusercontent.com/41984171/121666383-25c5b400-cae4-11eb-8ddd-6e3713062ed1.png)

* Xavierの初期値　![image](https://user-images.githubusercontent.com/41984171/121667711-87d2e900-cae5-11eb-9b10-01111a204eb0.png)

* Heの初期値　![image](https://user-images.githubusercontent.com/41984171/121667873-b18c1000-cae5-11eb-9f72-0ac460a777b9.png)

* Heの初期値＋ReLU関数　![image](https://user-images.githubusercontent.com/41984171/121668210-092a7b80-cae6-11eb-8397-1d3350fb1308.png)

* Heの初期値＋tanh関数　![image](https://user-images.githubusercontent.com/41984171/121668429-3f67fb00-cae6-11eb-9d29-341f36b881f9.png)

### 確認テスト等考察
* 問「RNNのネットワークには大きく分けて3つの重みがある。ひとつは入力から現在の中間層を定義する際にかけられる重み、ひとつは中間層から出力を定義する際にかけられる重みである。残りひとつの重みについて説明せよ」
    * 前の中間層からの入力に対する重み
* 演習チャレンジ「構文木」の問題
    * 単語同士の特徴量を合体させるとき、それぞれの特徴を維持するにはどうするか？を考える。
* RNNの図の中のy(1)を数式で表す（中間層の出力はシグモイド関数g(x)を用いる）
    * y(1) = g(W(out)*S(1) + C), s(1) = f(w(in)*x(1) + w*s(0) +b)
* コード演習問題：中間層から中間層への出力（チャレンジ問題）
    * 上記の「数学的記述3」を参照

## LSTM
### 要点のまとめ
* 時系列を遡るほど勾配が消失していく問題への解決策として、構造自体を変えることで対応したのがLSTM
* 勾配消失問題と勾配爆発問題
* LSTMはRNNの一種。CEC (Constant Error Carousel) を取り囲むように様々な要素が配置されている
* CEC：記憶する部分。学習機能を分離してCECには記憶する機能だけをもたせている
* 入力ゲート：CECに覚え方を渡す
* 出力ゲート：CECに記憶を使う方法を渡す
* 忘却ゲート：過去の情報がいらなくなった場合、そのタイミングで情報を忘却する機能
* 覗き穴結合：CEC自身の値に、重み行列を介して伝播可能にした構造⇒あまり性能の改善はみられなかった

### 実装演習
（LSTMとGRUをまとめてGRUの項参照）

### 確認テスト等考察
* 演習チャレンジ：勾配爆発を防ぐ方法⇒**勾配クリッピング**（勾配のノルムが閾値を超えたら勾配のノルムを閾値に正規化する）
* プログラムは基本文法は覚える必要あるが、他は実装しながら必要に応じて調べればよい
* E資格で知らないものが出てきたら周りの情報から推測するしかない
* 問「…なくなても影響を及ぼさない単語。どのゲートが作用するか」⇒忘却ゲート
* 演習チャレンジ：CECに覚えさせる情報　⇒モデルを見ながら考える（図を見比べてコードを考える問題は頻出）

## GRU
### 要点のまとめ
* LSTMの改良版。LSTMではパラメータ数が多く、計算負荷が高くなる問題があった。
* パラメータを大幅に削減。計算負荷が低いというメリット。
* 内積演算ユニット、更新ゲート、リセットゲート

### 実装演習
* %tensorflow_version 1.x　追加
* ライブラリに用意されている　![image](https://user-images.githubusercontent.com/41984171/121695764-54548680-cb06-11eb-8977-22bde308cd43.png)
* プログラムの実行結果　![image](https://user-images.githubusercontent.com/41984171/121696236-d3e25580-cb06-11eb-9424-3f1ebd5043e8.png)

### 確認テスト等考察
* 問「LSTMとCECが抱える課題について、それぞれ簡潔に述べよ」
    * LSTMはパラメータが多いために計算量が大きくなるという課題がある。CECは勾配が1で学習能力がないという課題があり、入力ゲート、出力ゲート、忘却ゲートというパラメータが必要となっている。
* 演習チャレンジ：概念図と見比べながら解けばできる
* 問「LSTMとGRUの違いを簡潔に述べよ」
    * LSTMよりGRUの方が計算量が少ない

## 双方向RNN
### 要点のまとめ
### 実装演習
### 確認テスト等考察

## Seq2Seq
### 要点のまとめ
### 実装演習
### 確認テスト等考察

## Word2vec
### 要点のまとめ
### 実装演習
### 確認テスト等考察

## Attention Mechanism
### 要点のまとめ
### 実装演習
### 確認テスト等考察

***
# 深層学習Day4

## 強化学習
## AlphaGo
## 軽量化・高速化技術
## 応用モデル
## Transformer
## 物体検知・セグメンテーション