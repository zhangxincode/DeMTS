# Dataset Downloads

| Dataset argument | Download source | Expected location |
| --- | --- | --- |
| `triviaqa` | [TriviaQA project page](https://nlp.cs.washington.edu/triviaqa/). Select **Download unfiltered TriviaQA version 1.0**. | `triviaqa-unfiltered/unfiltered-web-train.json` and `triviaqa-unfiltered/unfiltered-web-dev.json` |
| `hotpotqa` | [HotpotQA on Hugging Face](https://huggingface.co/datasets/hotpotqa/hotpot_qa). Use the `distractor` configuration. | `hotpot_qa_distractor/`, saved with Hugging Face Datasets |
| `commonsenseqa` | [CommonsenseQA on Hugging Face](https://huggingface.co/datasets/tau/commonsense_qa). | `commonsense_qa/`, saved with Hugging Face Datasets |

Paths are relative to this directory unless you set `DEMTS_DATA_DIR`. See the [preparation commands](../README.md#datasets) for extracting TriviaQA and preparing the Hugging Face datasets.
