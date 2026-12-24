# Does reversing the question reverse the ranking?

Give an encoder the same two rules. Ask which rule **requires** a staff escort, then ask which one **allows entry alone**. A score can move in the right direction and still put the same rule first twice.

[Original bilingual fixtures](https://gist.github.com/liuzhao48252/c2bf530af8f11e03fec1d1e84345782e/498d7a69cc8a4935946b043fef061b5900cb699d) · [External run](https://github.com/webmachinelearning/built-in-ai-evals/issues/3#issuecomment-7875283465) · [Metric discussion](https://github.com/webmachinelearning/built-in-ai-evals/issues/3#issuecomment-7924872430) · [Follow-up](https://github.com/webmachinelearning/built-in-ai-evals/issues/3#issuecomment-7934261123)

## Check the published margins offline

Python 3.9+ with the standard library. From the repository root run

```sh
python3 retrieval.py
python3 -m unittest -v
```

![Of 20 pairs, 19 versus 18 move in the requested direction and 4 versus 5 pass both rankings.](rankings.svg)

| Check | EmbeddingGemma reference | Chrome SemanticEmbedder |
|---|---:|---:|
| Main query ranked the designated rule first | 10/20 | 10/20 |
| Preference moved toward the requested rule | 19/20 | 18/20 |
| Both directional queries ranked the requested rule first | 4/20 | 5/20 |
| Preference moved but at least one ranking failed | 15/20 | 13/20 |

Only two pairs pass both directions in both systems. The script prints their IDs. [margins.csv](margins.csv) transcribes the signed numbers published by **frostyhand** in the linked external run. The PyTorch reference used revision `57c266a7` and Chrome used 159.0.8154.108. This replay uses the published precision. Keep full precision for new runs.

## How it works

The [main](webml-v2.jsonl) file has ten synthetic scenarios in English and Simplified Chinese. They cover escorts, deadlines, thresholds, exceptions and approvals. Each ID appears again in [A](webml-v2-query-a.jsonl) and [B](webml-v2-query-b.jsonl). The candidates swap roles. Join by ID across files and use `pair_id` across languages. The 60 rows share scenarios.

Each signed margin is cosine similarity to the requested candidate minus similarity to the other candidate. A tie counts as no win. For the reference run of `helpdesk-escort-01-zh-Hans`, A = −0.061655 and B = +0.074827. Their sum is +0.013172, yet A loses. Movement needs A + B > 0. Getting both right needs A > 0 **and** B > 0.

## Run an encoder

For a fresh CPU run, supply an authorized local copy of the [FP32 ONNX export](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/75a84c732f1884df76bec365346230e32f582c82) with `tokenizer.json`, `onnx/model.onnx` and its external weights. Use a separate environment with Python 3.11 or 3.12.

```sh
python3 -m pip install numpy tokenizers onnxruntime==1.23.2
python3 retrieval.py --onnx /path/to/model --out local.csv
python3 retrieval.py --scores local.csv
```

The runner adds the search query and document prefixes once, expects 768 pooled dimensions and writes a new CSV. For another implementation supply `id,local_main,local_a,local_b` with all 20 IDs. Record the model revision, runtime and precision. [My local setup](https://github.com/webmachinelearning/built-in-ai-evals/issues/3#issuecomment-7868887250) and [revised fixtures](https://github.com/webmachinelearning/built-in-ai-evals/issues/3#issuecomment-7870676186) are separate from the external results above.

The designated main answer is a fixture label. Either rule could apply in a real help centre. Amount is the only criterion in the threshold cases. These small paired checks cannot establish general comprehension or browser performance. Independent translation review is pending.

Zhao Liu · Original synthetic fixtures under [Apache 2.0](LICENSE). AI assistance supported drafting, translation, coding and analysis. External measurements retain their attribution. This is an independent project.
