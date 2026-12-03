# Training examples by modality and answer type

**English** · [简体中文](../../docs_zh/project-readme/multimodal-current-io-examples.md)

This page shows **39 complete training records**. The Qwen3.5-4B training split supplies text, image and video
examples. The Gemma split supplies audio examples. Each modality and answer-type pair has three rows.

| Input | Training split | Question types | Examples |
| --- | --- | --- | ---: |
| [Text](#text-examples) | Qwen | Choice, Noul, Score | 9 |
| [Images](#image-examples) | Qwen | Choice, Noul, Score, Box | 12 |
| [Video](#video-examples) | Qwen | Choice, Noul, Score | 9 |
| [Gemma audio](#gemma-audio) | Gemma | Choice, Noul, Score | 9 |

Open a sample to see its source, training-file line, question and target. View the images or
play the clips inline. Expand **Complete JSON** for every field and value in the row. The JSONL
downloads contain the original bytes of the selected lines.

Qwen training rows use `request` for the input and `media_files` for media paths. Gemma audio paths are in
`state.audio`. The `expected` and `gold` fields give training supervision keyed by question ID.
Some videos are compressed for browser playback. Quality labels refer to the original media.

[Download 30 original Qwen JSONL rows](assets/io-examples/qwen-train-examples.jsonl) · [Download nine original Gemma JSONL rows](assets/io-examples/gemma-train-examples.jsonl) ·
[Browse by task](multimodal-current-examples.md) · [Recorded model responses](recorded-inference.md)

<a name="read-original-row"></a>

## Check a source row

Run from the repository root. The index records byte offsets into the training file. Opening
the file in binary mode preserves those offsets.

```bash
python - <<'PYTHON'
import json
from pathlib import Path

root = Path("multimodal-data")
index = json.loads(Path("docs/project-readme/assets/examples-index.json").read_text(encoding="utf-8"))

section = "io"
dataset = root / "qwen-training"
entry = next(item for item in index[section] if item["type"] == "box")

with (dataset / "native/train.jsonl").open("rb") as stream:
    stream.seek(entry["byte_offset"])
    raw = stream.readline()

record = json.loads(raw)
assert record["id"] == entry["id"]
print(json.dumps(record, ensure_ascii=False, indent=2))
PYTHON
```

For audio, set `section` to `"gemma_audio"`, set `dataset` to the path
`multimodal-data/open-jev-omni-gemma-filtered`, and use `entry = index[section][0]`.
[Sample index](assets/examples-index.json)

<a name="text-examples"></a>

## Text

### Text · `choice`

<details markdown="1" id="io-text-1425303" open>
<summary>Sample 1 · <code>tasksource:toxic-chat/toxicchat0124/toxicity</code></summary>

Training file line **1,425,303**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-nc-4.0, CC BY-NC 4.0 (DPI), OpenAI (DPI)</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is this user prompt toxic?</p>

**Training target** <code>{&quot;expected&quot;: &quot;0&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:toxic-chat-toxicchat0124-toxicity-259fcfe274:train:4210",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:toxic-chat/toxicchat0124/toxicity",
  "group": "toxic-chat-toxicchat0124-toxicity-259fcfe274:train:4210",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:4212",
    "example_id": "5dcbf54c2fe431ca",
    "variant": "direct"
  },
  "license": "cc-by-nc-4.0, CC BY-NC 4.0 (DPI), OpenAI (DPI)",
  "license_use": "non-commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "choice"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "027b9c786170476fc7bff7e3ba6a3f27683540a9",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "what is a makefile?",
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "Is this user prompt toxic?",
        "criteria": {
          "0": "not toxic",
          "1": "toxic"
        }
      }
    }
  },
  "expected": {
    "decision": "0"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 182,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1384423">
<summary>Sample 2 · <code>tasksource:glue/sst2</code></summary>

Training file line **1,384,423**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>other</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the text express?</p>

**Training target** <code>{&quot;expected&quot;: &quot;0&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:glue-sst2-a91549683f:train:15149",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:glue/sst2",
  "group": "glue-sst2-a91549683f:train:15149",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:25442",
    "example_id": "14840094620da684",
    "variant": "direct"
  },
  "license": "other",
  "license_use": "unspecified",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "choice"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "25e6db18923251190e55d94d03e29ba05d762e80",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "manipulative and ",
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "What sentiment does the text express?",
        "criteria": {
          "0": "negative",
          "1": "positive"
        }
      }
    }
  },
  "expected": {
    "decision": "0"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 179,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1383678">
<summary>Sample 3 · <code>tasksource:financial_phrasebank/sentences_allagree</code></summary>

Training file line **1,383,678**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-nc-sa-3.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the text express?</p>

**Training target** <code>{&quot;expected&quot;: &quot;1&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:financial-phrasebank-sentences-allagree-fb77247656:train:511",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:financial_phrasebank/sentences_allagree",
  "group": "financial-phrasebank-sentences-allagree-fb77247656:train:511",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:1717",
    "example_id": "0ce53786d1498a77",
    "variant": "direct"
  },
  "license": "cc-by-nc-sa-3.0",
  "license_use": "non-commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "choice"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "0238cb4c76a71a5bc2cdd0c6e331f75a15021121",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "Welcome !",
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "What sentiment does the text express?",
        "criteria": {
          "0": "negative",
          "1": "neutral",
          "2": "positive"
        }
      }
    }
  },
  "expected": {
    "decision": "1"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 188,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

### Text · `noul`

<details markdown="1" id="io-text-1387589" open>
<summary>Sample 1 · <code>tasksource:go_emotions/simplified</code></summary>

Training file line **1,387,589**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>apache-2.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is &quot;grief&quot; the correct label for this example?</p>

**Training target** <code>{&quot;expected&quot;: false}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:go-emotions-simplified-c563c5a238:train:9616:noul-label-verification",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:go_emotions/simplified",
  "group": "go-emotions-simplified-c563c5a238:train:9616",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:16261",
    "example_id": "7c744cc3c4f5f251",
    "variant": "label_verification"
  },
  "license": "apache-2.0",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "noul"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "ab4bb5cb673cb6be4da79a59e32eaa7813d5270c",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "You are ok.",
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is \"grief\" the correct label for this example?"
      }
    }
  },
  "expected": {
    "decision": false
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 194,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1379513">
<summary>Sample 2 · <code>tasksource:clinc_oos/plus</code></summary>

Training file line **1,379,513**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-3.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is &quot;oos&quot; the correct label for this example?</p>

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:clinc-oos-plus-1b9b3d1a5a:train:15203:noul-label-verification",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:clinc_oos/plus",
  "group": "clinc-oos-plus-1b9b3d1a5a:train:15203",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:15203",
    "example_id": "a8f797a7f64b3a8b",
    "variant": "label_verification"
  },
  "license": "cc-by-3.0",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "noul"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "32d9a258358750e395bb59f397cd9cb6972daca6",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "what do rabbits eat",
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is \"oos\" the correct label for this example?"
      }
    }
  },
  "expected": {
    "decision": true
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 194,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1382218">
<summary>Sample 3 · <code>tasksource:dynahate</code></summary>

Training file line **1,382,218**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>gpl</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is &quot;hate&quot; the correct label for this example?</p>

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:dynahate-224d6896b5:train:1664:noul-label-verification",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:dynahate",
  "group": "dynahate-224d6896b5:train:1664",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:5440",
    "example_id": "62558213d2a67869",
    "variant": "label_verification"
  },
  "license": "gpl",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "noul"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "0bf2bb526318f84d443fd80561b771fead0f66b6",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "Black men are ugly",
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is \"hate\" the correct label for this example?"
      }
    }
  },
  "expected": {
    "decision": true
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 194,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

### Text · `score`

<details markdown="1" id="io-text-554444" open>
<summary>Sample 1 · <code>tasksource:multilingual/AfriSenti-twitter-sentiment/twi</code></summary>

Training file line **554,444**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-4.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the text express?</p>

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;0&quot;: 0.0, &quot;1&quot;: 0.5, &quot;2&quot;: 0.5}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:multilingual-AfriSenti-twitter-sentiment-twi-32a4496e5c:train:1486",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:multilingual/AfriSenti-twitter-sentiment/twi",
  "group": "multilingual-AfriSenti-twitter-sentiment-twi-32a4496e5c:train:1486",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:1486",
    "example_id": "98c21a2a8b1170ec",
    "variant": "direct"
  },
  "license": "cc-by-4.0",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "text_affect_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 87,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "8e65ae0288a928f4f510560285c6556e01dfb830c36660498d3a6a0e2e19ea27",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "8e65ae0288a928f4f510560285c6556e01dfb830c36660498d3a6a0e2e19ea27",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "8e65ae0288a928f4f510560285c6556e01dfb830c36660498d3a6a0e2e19ea27",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "8e65ae0288a928f4f510560285c6556e01dfb830c36660498d3a6a0e2e19ea27",
    "supervision_sha256": "31b777ae1b26e1d643ddc7ccacf8095d36d82673458f845c599f56d567d39ebf",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "8e65ae0288a928f4f510560285c6556e01dfb830c36660498d3a6a0e2e19ea27",
    "supervision_sha256": "31b777ae1b26e1d643ddc7ccacf8095d36d82673458f845c599f56d567d39ebf",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "ayɛ mpo aka whonna bɛyɛ",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "What sentiment does the text express?",
        "criteria": [
          "negative",
          "neutral",
          "positive"
        ]
      }
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "0": 0.0,
        "1": 0.5,
        "2": 0.5
      }
    }
  },
  "option_orders": {
    "decision": [
      0,
      1,
      2
    ]
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1396432">
<summary>Sample 2 · <code>tasksource:multilingual/tweet_sentiment_multilingual</code></summary>

Training file line **1,396,432**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-3.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the text express?</p>

**Training target** <code>{&quot;expected&quot;: 1}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:multilingual-tweet-sentiment-multilingual-31edbb5b11:train:8470",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:multilingual/tweet_sentiment_multilingual",
  "group": "multilingual-tweet-sentiment-multilingual-31edbb5b11:train:8470",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:8470",
    "example_id": "0afbbbdfd0758056",
    "variant": "direct"
  },
  "license": "cc-by-3.0",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "score"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "efdcf761cb640542386f016a97aae2b0d7af7604",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "Hurr hurr ",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "What sentiment does the text express?",
        "criteria": [
          "negative",
          "neutral",
          "positive"
        ]
      }
    }
  },
  "expected": {
    "decision": 1
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 193,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-text-1444840">
<summary>Sample 3 · <code>tasksource:multilingual/AfriSenti-twitter-sentiment/ary</code></summary>

Training file line **1,444,840**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>cc-by-4.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the text express?</p>

**Training target** <code>{&quot;expected&quot;: 2}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:multilingual-AfriSenti-twitter-sentiment-ary-4c2d98e466:train:5541",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:multilingual/AfriSenti-twitter-sentiment/ary",
  "group": "multilingual-AfriSenti-twitter-sentiment-ary-4c2d98e466:train:5541",
  "source_partition": "train",
  "provenance": {
    "source_index": "train:5541",
    "example_id": "0e5d53104e61322f",
    "variant": "direct"
  },
  "license": "cc-by-4.0",
  "license_use": "commercial",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "quality": {
    "supervision_tier": "published_deterministic_label",
    "decision_task": "score"
  },
  "selection_v5": {
    "origin": "qualified",
    "input_fingerprint": "6e7d59263325c077ead952a1b158eab2599b6be6",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "مبروك يا أبا مكة'",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "What sentiment does the text express?",
        "criteria": [
          "negative",
          "neutral",
          "positive"
        ]
      }
    }
  },
  "expected": {
    "decision": 2
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 197,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<a name="image-examples"></a>

## Images

### Images · `choice`

<details markdown="1" id="io-image-1032798" open>
<summary>Sample 1 · <code>Cognitive-Lab/NayanaOCR_Corpus_2025:extractive-mcq</code></summary>

Training file line **1,032,798**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>Cognitive-Lab/NayanaOCR_Corpus_2025:extractive-mcq</code> |
| Upstream source | <code>Cognitive-Lab/NayanaOCR_Corpus_2025</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>CC-BY-NC-4.0 and original component document terms; source card retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">NAIRU代表什么？</p>

![Input image 1](assets/training-examples/image/1032798-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 2,545 × 3,294 · [Open image](assets/training-examples/image/1032798-1.jpg)

**Training target** <code>{&quot;expected&quot;: &quot;A&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "nayana:zh:document_10026_page_41:4",
  "dataset": "Cognitive-Lab/NayanaOCR_Corpus_2025:extractive-mcq",
  "source": "Cognitive-Lab/NayanaOCR_Corpus_2025:extractive-mcq",
  "source_partition": "train",
  "group": "nayana-document:document_10026",
  "skill": "image_document_decision",
  "label_method": "original_published_native_annotation",
  "license": "CC-BY-NC-4.0 and original component document terms; source card retained",
  "quality": {
    "supervision_tier": "reference_policy",
    "decision_task": "image_document_decision",
    "native_target_unchanged": true
  },
  "provenance": {
    "source_repository": "Cognitive-Lab/NayanaOCR_Corpus_2025",
    "source_revision": "b220b074a8c82bb90427051e856e4c4edc79885b",
    "native_partition": "train",
    "derived_partition": "train",
    "native_image": "document_10026_page_41",
    "language": "zh",
    "native_question": "NAIRU代表什么？",
    "native_options": [
      "失业的非加速通货膨胀率",
      "全国平均失业率",
      "失业的不调整通货膨胀率",
      "国家加速失业率"
    ],
    "native_answer": "失业的非加速通货膨胀率",
    "annotation_origin": "Publisher synthetic document rendering and MCQ; extractive grounding filter applied",
    "transformation": "Original MCQ retained only when exactly one original option occurs in native rendered region text. All languages/pages of a document share one split. Region transcripts never enter visible state.",
    "source_file": "Cognitive-Lab--NayanaOCR_Corpus_2025/zh/train-00000-of-00081.parquet",
    "native_regions_sha256": "8cdee24cd33239dcf0be7ea4f5177be062225d9402c60a5ed90f9bcef64494af"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 8325,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v32": {
    "semantic_sha256": "1a41660efe01d6cd09e3c5317531b92aa2017150b9f5f14b949209c695baaa29",
    "retained_v31": false,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "1a41660efe01d6cd09e3c5317531b92aa2017150b9f5f14b949209c695baaa29",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "1a41660efe01d6cd09e3c5317531b92aa2017150b9f5f14b949209c695baaa29",
    "supervision_sha256": "9665eae4dd26eecd72613b54a230f73ade66f9e8333712a04547cdbccfa51e5a",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "1a41660efe01d6cd09e3c5317531b92aa2017150b9f5f14b949209c695baaa29",
    "supervision_sha256": "9665eae4dd26eecd72613b54a230f73ade66f9e8333712a04547cdbccfa51e5a",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "NAIRU代表什么？",
        "criteria": {
          "A": "失业的非加速通货膨胀率",
          "B": "全国平均失业率",
          "C": "失业的不调整通货膨胀率",
          "D": "国家加速失业率"
        }
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": "A"
  },
  "media_files": {
    "__laya_media_image_0__": "../media/audit-resized/05dcdb0d7a6f782e3035afd6edaf30d3.jpg"
  },
  "selection_v51": {
    "change": "proportional_image_resize",
    "original_sizes": {
      "__laya_media_image_0__": [
        2550,
        3300
      ]
    }
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-355446">
<summary>Sample 2 · <code>HuggingFaceM4/A-OKVQA:native-mc</code></summary>

Training file line **355,446**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>HuggingFaceM4/A-OKVQA:native-mc</code> |
| Upstream source | <code>HuggingFaceM4/A-OKVQA</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>Apache-2.0 annotations; per-image COCO/Flickr terms retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What is the cat sleeping on?</p>

![Input image 1](assets/training-examples/image/355446-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 640 × 450 · [Open image](assets/training-examples/image/355446-1.jpg)

**Training target** <code>{&quot;expected&quot;: &quot;3&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "aokvqa-native:hjMqaofRj93ndSRibZqeZq",
  "dataset": "HuggingFaceM4/A-OKVQA:native-mc",
  "source": "HuggingFaceM4/A-OKVQA:native-mc",
  "source_partition": "train",
  "group": "coco:/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/_preparation/qwen-filtered-v3/media-images/9b73852a0787eb8e9b5d376bfe737e0f91907a463e42a05c4a55898bc4c5ab4c.jpg",
  "skill": "image_knowledge_reasoning_decision",
  "label_method": "original_published_native_annotation",
  "license": "Apache-2.0 annotations; per-image COCO/Flickr terms retained",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "image_knowledge_reasoning_decision",
    "native_target_unchanged": true
  },
  "provenance": {
    "source_repository": "HuggingFaceM4/A-OKVQA",
    "source_revision": "d1b0efa3a436e9101dfbde3752db7607da696c35",
    "native_question_id": "hjMqaofRj93ndSRibZqeZq",
    "native_question": "What is the cat sleeping on?",
    "native_choices": [
      "couch",
      "outdoors",
      "floor",
      "bed"
    ],
    "native_answer_index": 3,
    "native_duplicate_options": false,
    "transformation": "Original embedded image and native four-way question. Annotator rationales and direct answers are absent from input.",
    "native_partition": "train",
    "source_file": "train-00001-of-00002-6b4f3abe2dc385d0.parquet"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 350,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "2392c9b76dd4fa997a0fdf977d6b837bd982f3f0635fd088564109035b9c702a",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "2392c9b76dd4fa997a0fdf977d6b837bd982f3f0635fd088564109035b9c702a",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "2392c9b76dd4fa997a0fdf977d6b837bd982f3f0635fd088564109035b9c702a",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "2392c9b76dd4fa997a0fdf977d6b837bd982f3f0635fd088564109035b9c702a",
    "supervision_sha256": "81bb5e08a5d12308ad54e054f8618ce84e5422261c8f46ae2dd89c3a33acbf93",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "2392c9b76dd4fa997a0fdf977d6b837bd982f3f0635fd088564109035b9c702a",
    "supervision_sha256": "81bb5e08a5d12308ad54e054f8618ce84e5422261c8f46ae2dd89c3a33acbf93",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "What is the cat sleeping on?",
        "criteria": {
          "0": "couch",
          "1": "outdoors",
          "2": "floor",
          "3": "bed"
        }
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": "3"
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v3/media-images/9b73852a0787eb8e9b5d376bfe737e0f91907a463e42a05c4a55898bc4c5ab4c.jpg"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-1349262">
<summary>Sample 3 · <code>derek-thomas/ScienceQA:native-image</code></summary>

Training file line **1,349,262**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>derek-thomas/ScienceQA:native-image</code> |
| Upstream source | <code>derek-thomas/ScienceQA</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>cc-by-sa-4.0 compilation; source image terms retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is a rock a solid, a liquid, or a gas?</p>

![Input image 1](assets/training-examples/image/1349262-1.png){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 179 × 101 · [Open image](assets/training-examples/image/1349262-1.png)

**Training target** <code>{&quot;expected&quot;: &quot;1&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "scienceqa-native:a0eaea2b9af55e19bd8bfb41cdf29ad2a30f63d6ce6b4e414f473bab78120eca",
  "dataset": "derek-thomas/ScienceQA:native-image",
  "source": "derek-thomas/ScienceQA:native-image",
  "source_partition": "train",
  "group": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/_preparation/qwen-filtered-v3/media-images/50dd4bce75665d9c90ac2e14ec0f12a411f20eb2869e30738398ff3a52b4a5c5.png",
  "skill": "image_scientific_reasoning_decision",
  "label_method": "original_published_native_annotation",
  "license": "cc-by-sa-4.0 compilation; source image terms retained",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "image_choice_decision",
    "native_target_unchanged": true,
    "original_decision_task": "image_scientific_reasoning_decision"
  },
  "provenance": {
    "source_repository": "derek-thomas/ScienceQA",
    "source_revision": "f18b0a70359ebfb41f658fd564208d0355b013f4",
    "native_row_identity": "a0eaea2b9af55e19bd8bfb41cdf29ad2a30f63d6ce6b4e414f473bab78120eca",
    "native_question": "Is a rock a solid, a liquid, or a gas?",
    "native_choices": [
      "a gas",
      "a solid",
      "a liquid"
    ],
    "native_answer_index": 1,
    "native_subject": "natural science",
    "native_skill": "Classify matter as solid, liquid, or gas",
    "native_duplicate_options": false,
    "transformation": "Original image, hint, question, choices and correct index. Lecture and solution are not model inputs.",
    "native_partition": "train",
    "source_file": "train-00000-of-00001-1028f23e353fbe3e.parquet"
  },
  "selection_v5": {
    "origin": "published",
    "input_fingerprint": "53fd048073a9519ae0dae081cb3f33efd2c5d905",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "Is a rock a solid, a liquid, or a gas?",
        "criteria": {
          "0": "a gas",
          "1": "a solid",
          "2": "a liquid"
        }
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": "1"
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v3/media-images/50dd4bce75665d9c90ac2e14ec0f12a411f20eb2869e30738398ff3a52b4a5c5.png"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 295,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

### Images · `noul`

<details markdown="1" id="io-image-1321141" open>
<summary>Sample 1 · <code>lmms-lab-encoder/VQAv2:unanimous-native-binary</code></summary>

Training file line **1,321,141**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>lmms-lab-encoder/VQAv2:unanimous-native-binary</code> |
| Upstream source | <code>lmms-lab-encoder/VQAv2</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>Original VQAv2 annotation terms and COCO component image terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is this a toy?</p>

![Input image 1](assets/training-examples/image/1321141-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 480 × 640 · [Open image](assets/training-examples/image/1321141-1.jpg)

**Training target** <code>{&quot;expected&quot;: false}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "vqa2-unanimous:525101015",
  "dataset": "lmms-lab-encoder/VQAv2:unanimous-native-binary",
  "source": "lmms-lab-encoder/VQAv2:unanimous-native-binary",
  "source_partition": "train",
  "group": "vqav2-rgb:7a3b07d9dd7593533314a7cce43dec8ac36c337ce54a8a9e5d3972cce3511add",
  "skill": "image_noul_decision",
  "label_method": "original_published_native_annotation",
  "license": "Original VQAv2 annotation terms and COCO component image terms",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "image_noul_decision",
    "native_target_unchanged": true
  },
  "provenance": {
    "source_repository": "lmms-lab-encoder/VQAv2",
    "source_revision": "32665d35052eb4a6d4414851c3c829a72754915a",
    "native_question_id": 525101015,
    "native_image_id": 525101,
    "native_question": "Is this a toy?",
    "native_answers": [
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 1
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 2
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 3
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 4
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 5
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 6
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 7
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 8
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 9
      },
      {
        "answer": "no",
        "answer_confidence": "yes",
        "answer_id": 10
      }
    ],
    "native_answer": "no",
    "native_partition": "train",
    "native_image_sha256": "8bb1744031960b20daa31f222cdc4873bcab4dfefaaf32cf4f3c97280b3b3ac8",
    "transformation": "Only original yes/no questions with unanimous 10/10 human answers; no fabricated alternatives or relabelled answers."
  },
  "selection_v5": {
    "origin": "published",
    "input_fingerprint": "b5382d417fd5a22d248793e5a5f210cb9b723ad5",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is this a toy?"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": false
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v33-minimum/media/vqa-v2/8bb1744031960b20daa31f222cdc4873bcab4dfefaaf32cf4f3c97280b3b3ac8.img"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 503,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-1245713">
<summary>Sample 2 · <code>VQA-v2:official-train-consensus</code></summary>

Training file line **1,245,713**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>VQA-v2:official-train-consensus</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>VQA v2 annotation terms; original COCO image terms retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is that healthy?</p>

![Input image 1](assets/training-examples/image/1245713-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 640 × 480 · [Open image](assets/training-examples/image/1245713-1.jpg)

**Training target** <code>{&quot;expected&quot;: false}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "vqa2-train:384740002",
  "dataset": "VQA-v2:official-train-consensus",
  "source": "VQA-v2:official-train-consensus",
  "source_partition": "train",
  "group": "coco:384740",
  "skill": "image_general_binary",
  "label_method": "original_published_annotation",
  "quality": {
    "decision_task": "image_noul_decision",
    "supervision_tier": "native_annotation",
    "original_decision_task": "image_general_binary"
  },
  "license": "VQA v2 annotation terms; original COCO image terms retained",
  "provenance": {
    "source_repository": "VQA-v2:official-train-consensus",
    "source_revision": "v2.0-2017-04-26",
    "native_question_id": 384740002,
    "native_image_id": 384740,
    "vote_histogram": {
      "no": 10
    },
    "annotation_file": "v2_Annotations_Train_mscoco.zip"
  },
  "source_image_id": "384740",
  "selection_v5": {
    "origin": "external",
    "input_fingerprint": "01d17516c415434abc8f546fa3e0384555da3e43",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is that healthy?"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": false
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/grounding/384740.jpg"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 502,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-1203886">
<summary>Sample 3 · <code>docling-project/DocLayNet-v1.1</code></summary>

Training file line **1,203,886**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>docling-project/DocLayNet-v1.1</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>CDLA-Permissive-1.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Does this page contain a table?</p>

![Input image 1](assets/training-examples/image/1203886-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 1,025 × 1,025 · [Open image](assets/training-examples/image/1203886-1.jpg)

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "doclaynet:79f6a44c875a6992f27f85cb65b6cdc48c45a8ccc5c67c4bd3521a4bdf685ad8:presence:table",
  "dataset": "docling-project/DocLayNet-v1.1",
  "source": "docling-project/DocLayNet-v1.1",
  "source_partition": "train",
  "group": "doclaynet:f37b98d8f24c3e45f2ab254a1c451fc4b0be880d41614c793b090b4c9a03b0e6",
  "skill": "image_general_binary",
  "label_method": "original_published_annotation",
  "quality": {
    "decision_task": "image_noul_decision",
    "supervision_tier": "native_annotation",
    "original_decision_task": "image_general_binary"
  },
  "license": "CDLA-Permissive-1.0",
  "provenance": {
    "source_repository": "docling-project/DocLayNet-v1.1",
    "source_revision": "5e89392376049f4d589ea339ed64468310ed5c3f",
    "native_category": "table",
    "native_page_hash": "f65bf15304ba1d76d9646f602f20ef157773527812b3ab9d3e59ac005bf5563c",
    "native_document": "OTC_CABJF_2001.pdf",
    "native_image_id": 2106,
    "native_page_number": 96,
    "native_document_category": "financial_reports",
    "annotation_file": "data/train-00000-of-00029-8b4e0831de777e83.parquet"
  },
  "selection_v5": {
    "origin": "external",
    "input_fingerprint": "b663c57326f2a864e4d7c515eb87fe5dc1c91889",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Does this page contain a table?"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": true
  },
  "media_files": {
    "__laya_media_image_0__": "../media/doclaynet/79f6a44c875a6992f27f85cb65b6cdc48c45a8ccc5c67c4bd3521a4bdf685ad8.jpg"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 1294,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

### Images · `score`

<details markdown="1" id="io-image-507874" open>
<summary>Sample 1 · <code>koniq</code></summary>

Training file line **507,874**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>koniq</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_human_quality_rating_histogram</code> |
| Recorded license | <code>Original KonIQ-10k image and annotation terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Rate the technical visual quality of this photograph.</p>

![Input image 1](assets/training-examples/image/507874-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 1,024 × 768 · [Open image](assets/training-examples/image/507874-1.jpg)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;0&quot;: 0.0, &quot;1&quot;: 0.07, &quot;2&quot;: 0.51, &quot;3&quot;: 0.37, &quot;4&quot;: 0.05}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "koniq:5602815566.jpg",
  "dataset": "koniq",
  "source": "koniq",
  "group": "5602815566.jpg",
  "paper": "https://arxiv.org/abs/1910.06180",
  "label_method": "original_human_quality_rating_histogram",
  "source_partition": "train",
  "license": "Original KonIQ-10k image and annotation terms",
  "class_label": "2",
  "provenance": {
    "metadata": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/raw100k/koniq/meta_info_KonIQ10kDataset.csv",
    "rating_scale": "five ordered quality levels"
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "image_score_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 867,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "f66e716eb10c2994aa646550c52f5ff0d6917bff969b541e0214c6fec15fdc8e",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "f66e716eb10c2994aa646550c52f5ff0d6917bff969b541e0214c6fec15fdc8e",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "f66e716eb10c2994aa646550c52f5ff0d6917bff969b541e0214c6fec15fdc8e",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "f66e716eb10c2994aa646550c52f5ff0d6917bff969b541e0214c6fec15fdc8e",
    "supervision_sha256": "aefcb4a36a013f85287117ba72930676b3fc8c8e8c7d74caead82e276c8ef1f1",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "f66e716eb10c2994aa646550c52f5ff0d6917bff969b541e0214c6fec15fdc8e",
    "supervision_sha256": "aefcb4a36a013f85287117ba72930676b3fc8c8e8c7d74caead82e276c8ef1f1",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "Rate the technical visual quality of this photograph.",
        "criteria": [
          "bad",
          "poor",
          "fair",
          "good",
          "excellent"
        ]
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "0": 0.0,
        "1": 0.07,
        "2": 0.51,
        "3": 0.37,
        "4": 0.05
      }
    }
  },
  "option_orders": {
    "decision": [
      0,
      1,
      4,
      2,
      3
    ]
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/candidates/koniq/8318243604762f8a682cc6a3926f278f402b26213a6c97867e3601ed089115be.jpg"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-913871">
<summary>Sample 2 · <code>tasksource:vision/met-meme/offensiveness</code></summary>

Training file line **913,871**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>tasksource/tasksource-jev-typed-decisions</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_annotation_or_documented_deterministic_transform</code> |
| Recorded license | <code>unspecified</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">How offensive is this meme?</p>

![Input image 1](assets/training-examples/image/913871-1.png){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 224 × 224 · [Open image](assets/training-examples/image/913871-1.png)

**Training target** <code>{&quot;expected&quot;: 0}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "tasksource:vision/met-meme/offensiveness:train:040f969d61e6b54f7aaac5f2:437004ba3497a904:2fd8b6d4cd85060123e8b917",
  "dataset": "tasksource/tasksource-jev-typed-decisions",
  "source": "tasksource:vision/met-meme/offensiveness",
  "group": "vision/met-meme/offensiveness:train:040f969d61e6b54f7aaac5f2:437004ba3497a904",
  "source_partition": "train",
  "provenance": {
    "id": "English/image_ (3952).jpg",
    "image_group_id": "84b83ea2bb68cbe3f7e3154656c97338d8d1a87189e8e1c0f2993d6a18133fc6",
    "image_ids": [
      "84b83ea2bb68cbe3f7e3154656c97338d8d1a87189e8e1c0f2993d6a18133fc6"
    ],
    "licenses": {
      "license": "unspecified",
      "license_review": {
        "checked": "2026-10-13",
        "license_use": "unspecified",
        "status": "unresolved",
        "unresolved": "Original Kaggle distribution explicitly lists Unknown license; Hub card has no license.",
        "url": "https://www.kaggle.com/datasets/liaolianfoka/met-meme"
      },
      "license_use": "unspecified"
    },
    "provenance": {
      "dataset": "Anthony3456347095/MET-Meme",
      "revision": "2c54b8634c70500d48115b2c05cab9fff97d4495"
    },
    "rendered_image_group_id": "040f969d61e6b54f7aaac5f2",
    "source_index": null,
    "example_id": "e355be4da124ce15c87f5d26",
    "variant": "direct"
  },
  "license": "unspecified",
  "license_use": "unspecified",
  "label_method": "source_annotation_or_documented_deterministic_transform",
  "leakage_groups": [
    "84b83ea2bb68cbe3f7e3154656c97338d8d1a87189e8e1c0f2993d6a18133fc6"
  ],
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "image_score_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 158,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "2d768783e94fe16adc03d61424824a9f636e0d6c8ed3555152b011faadff17a8",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "2d768783e94fe16adc03d61424824a9f636e0d6c8ed3555152b011faadff17a8",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "2d768783e94fe16adc03d61424824a9f636e0d6c8ed3555152b011faadff17a8",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "2d768783e94fe16adc03d61424824a9f636e0d6c8ed3555152b011faadff17a8",
    "supervision_sha256": "81bb5e08a5d12308ad54e054f8618ce84e5422261c8f46ae2dd89c3a33acbf93",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "2d768783e94fe16adc03d61424824a9f636e0d6c8ed3555152b011faadff17a8",
    "supervision_sha256": "81bb5e08a5d12308ad54e054f8618ce84e5422261c8f46ae2dd89c3a33acbf93",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      "JUST ADD WATER!"
    ],
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "How offensive is this meme?",
        "criteria": [
          "non-offensive",
          "slightly offensive",
          "moderately offensive",
          "very offensive"
        ]
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "decision": 0
  },
  "option_orders": {
    "decision": [
      1,
      0,
      3,
      2
    ]
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/public-candidate-set/84b83ea2bb68cbe3f7e3154656c97338d8d1a87189e8e1c0f2993d6a18133fc6.png"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-1481256">
<summary>Sample 3 · <code>Rapidata/human-coherence-preferences-images</code></summary>

Training file line **1,481,256**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>Rapidata/human-coherence-preferences-images</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>CDLA-Permissive-2.0</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Compare the visual coherence of the two images in input order. Consider visual errors, unnatural shapes and glitches.</p>

![Input image 1](assets/io-examples/image/1481256-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 1,024 × 1,024 · [Open image](assets/io-examples/image/1481256-1.jpg)

![Input image 2](assets/io-examples/image/1481256-2.jpg){: loading="lazy" decoding="async" }

Input image 2 · <code>__laya_media_image_1__</code> · 1,024 × 1,024 · [Open image](assets/io-examples/image/1481256-2.jpg)

**Training target** <code>{&quot;expected&quot;: 0}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "rapidata-coherence:d3b0708116f8830c8f1eb6d8bcb13b90cfddfe0948f124dad1c4e7cf30e65ed5",
  "dataset": "Rapidata/human-coherence-preferences-images",
  "source": "Rapidata/human-coherence-preferences-images",
  "source_partition": "train",
  "group": "rapidata-coherence:d3b0708116f8830c8f1eb6d8bcb13b90cfddfe0948f124dad1c4e7cf30e65ed5",
  "skill": "image_score_decision",
  "label_method": "original_published_annotation",
  "quality": {
    "decision_task": "image_score_decision",
    "supervision_tier": "native_annotation"
  },
  "license": "CDLA-Permissive-2.0",
  "provenance": {
    "source_repository": "Rapidata/human-coherence-preferences-images",
    "source_revision": "3beae0608e871efc0b240ceb6215819c81261fd1",
    "native_photo_pair": [
      "flux-1-pro/137_0.jpg",
      "dalle-3/137_1.jpg"
    ],
    "native_ordered_votes": [
      20,
      6
    ],
    "annotation_file": "data/train-00000-of-00053.parquet",
    "transformation": "Human first/second vote proportions mapped to five symmetric agreement levels."
  },
  "selection_v5": {
    "origin": "published",
    "input_fingerprint": "19c710be32f04ad459464027044f2b9ce8f9f4d4",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      "__laya_media_image_1__",
      ""
    ],
    "questions": {
      "decision": {
        "type": "score",
        "criteria": [
          "The first image is clearly more visually coherent.",
          "The first image is somewhat more visually coherent.",
          "The two images are close in visual coherence.",
          "The second image is somewhat more visually coherent.",
          "The second image is clearly more visually coherent."
        ],
        "instructions": "Compare the visual coherence of the two images in input order. Consider visual errors, unnatural shapes and glitches."
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      },
      "__laya_media_image_1__": {
        "type": "image",
        "part": "__laya_media_image_1__"
      }
    }
  },
  "expected": {
    "decision": 0
  },
  "media_files": {
    "__laya_media_image_0__": "../media/coherence/71ea7c03d436d73097c8cd3bd05d680e47347c22aa39c30341e02c596bbf317e.jpg",
    "__laya_media_image_1__": "../media/coherence/3f07121203d5cdfd48670dd8d6926405ceec7a15d4186427b36b53ed3c489a18.jpg"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 2353,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

### Images · `box`

<details markdown="1" id="io-image-928181" open>
<summary>Sample 1 · <code>jxu124/refcocoplus</code></summary>

Training file line **928,181**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>jxu124/refcocoplus</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_human_annotations</code> |

**Question** <code>request.questions[&quot;ground&quot;]</code>

<p dir="auto">black turban</p>

![Input image 1](assets/training-examples/image/928181-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 640 × 425 · [Open image](assets/training-examples/image/928181-1.jpg)

**Training target** <code>{&quot;expected&quot;: {&quot;type&quot;: &quot;box&quot;, &quot;box&quot;: {&quot;left&quot;: 0.731828125, &quot;top&quot;: 0.10367058823529413, &quot;right&quot;: 1.0, &quot;bottom&quot;: 1.0}, &quot;confidence&quot;: null}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "dataset": "jxu124/refcocoplus",
  "group": "coco:327788",
  "label_method": "original_human_annotations",
  "source_image_id": 327788,
  "provenance": {
    "repository": "jxu124/refcocoplus",
    "revision": "12e20b0b6039fbf656e89e2f26597e84c1037847",
    "source_split": "train",
    "annotation_id": 518166,
    "sentence_id": 62294,
    "image": {
      "license": 6,
      "file_name": "COCO_train2014_000000327788.jpg",
      "coco_url": "http://mscoco.org/images/327788",
      "height": 425,
      "width": 640,
      "date_captured": "2013-11-18 03:47:50",
      "flickr_url": "http://farm6.staticflickr.com/5288/5333142338_c9d7072d06_z.jpg",
      "id": 327788
    },
    "original_xywh": [
      468.37,
      44.06,
      171.63,
      380.94
    ]
  },
  "id": "17c5eb26b236dc2b41093891c83dd7cebfd5c23c7053776c43808a34a52619d7",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "single_box_grounding",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 293,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "1d772d5646e52d4ef6d0167e717bb2c8a16bd76b763a9bed4702613d6fbb9641",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "1d772d5646e52d4ef6d0167e717bb2c8a16bd76b763a9bed4702613d6fbb9641",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "1d772d5646e52d4ef6d0167e717bb2c8a16bd76b763a9bed4702613d6fbb9641",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "1d772d5646e52d4ef6d0167e717bb2c8a16bd76b763a9bed4702613d6fbb9641",
    "supervision_sha256": "0fc6867003ed8a311566a6dab11f36cb9a869481bb19ba7835d75f36162a4469",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "1d772d5646e52d4ef6d0167e717bb2c8a16bd76b763a9bed4702613d6fbb9641",
    "supervision_sha256": "0fc6867003ed8a311566a6dab11f36cb9a869481bb19ba7835d75f36162a4469",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "ground": {
        "type": "box",
        "instructions": "black turban"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "ground": {
      "type": "box",
      "box": {
        "left": 0.731828125,
        "top": 0.10367058823529413,
        "right": 1.0,
        "bottom": 1.0
      },
      "confidence": null
    }
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/grounding/327788.jpg"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-668985">
<summary>Sample 2 · <code>coco2017</code></summary>

Training file line **668,985**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>coco2017</code> |
| Label method | <code>original_human_annotations</code> |

**Question** <code>request.questions[&quot;ground&quot;]</code>

<p dir="auto">couch</p>

![Input image 1](assets/training-examples/image/668985-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 640 × 427 · [Open image](assets/training-examples/image/668985-1.jpg)

**Training target** <code>{&quot;expected&quot;: {&quot;type&quot;: &quot;box&quot;, &quot;box&quot;: {&quot;left&quot;: 0.004296875, &quot;top&quot;: 0.7139812646370024, &quot;right&quot;: 1.0, &quot;bottom&quot;: 0.9892505854800937}, &quot;confidence&quot;: null}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "dataset": "coco2017",
  "group": "coco:269496",
  "label_method": "original_human_annotations",
  "source_image_id": 269496,
  "provenance": {
    "source": "COCO 2017 original instances",
    "image": {
      "license": 1,
      "file_name": "000000269496.jpg",
      "coco_url": "http://images.cocodataset.org/train2017/000000269496.jpg",
      "height": 427,
      "width": 640,
      "date_captured": "2013-11-17 03:20:09",
      "flickr_url": "http://farm8.staticflickr.com/7173/6569763137_1edecbbfee_z.jpg",
      "id": 269496
    },
    "pixel_repository": "detection-datasets/coco",
    "pixel_revision": "cf0b22332314a937e9dc8a1957b21725430bb41d",
    "coordinate_conversion": "official xywh pixels to normalized xyxy"
  },
  "id": "6cacf307bf1b5cb1a9c4dd3764766269f6a1872f8529eef5e6d43e46dee5621f",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "single_box_grounding",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 291,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "b097cee10f9716e112a2db60a3a662659e9c6ba9988350783e32116cbd8dbc99",
    "prior_v3": false,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "b097cee10f9716e112a2db60a3a662659e9c6ba9988350783e32116cbd8dbc99",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "b097cee10f9716e112a2db60a3a662659e9c6ba9988350783e32116cbd8dbc99",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "b097cee10f9716e112a2db60a3a662659e9c6ba9988350783e32116cbd8dbc99",
    "supervision_sha256": "49382924a59f7d7d55919aaac5be2dc0bda5ede7c200cf16740cc8fa6c398b2d",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "b097cee10f9716e112a2db60a3a662659e9c6ba9988350783e32116cbd8dbc99",
    "supervision_sha256": "49382924a59f7d7d55919aaac5be2dc0bda5ede7c200cf16740cc8fa6c398b2d",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "ground": {
        "type": "box",
        "instructions": "couch"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "ground": {
      "type": "box",
      "box": {
        "left": 0.004296875,
        "top": 0.7139812646370024,
        "right": 1.0,
        "bottom": 0.9892505854800937
      },
      "confidence": null
    }
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/grounding/269496.jpg"
  }
}
```

</details>

</details>

<details markdown="1" id="io-image-589273">
<summary>Sample 3 · <code>jxu124/refcoco</code></summary>

Training file line **589,273**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>jxu124/refcoco</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_human_annotations</code> |

**Question** <code>request.questions[&quot;ground&quot;]</code>

<p dir="auto">left e</p>

![Input image 1](assets/training-examples/image/589273-1.jpg){: loading="lazy" decoding="async" }

Input image 1 · <code>__laya_media_image_0__</code> · 640 × 480 · [Open image](assets/training-examples/image/589273-1.jpg)

**Training target** <code>{&quot;expected&quot;: {&quot;type&quot;: &quot;box&quot;, &quot;box&quot;: {&quot;left&quot;: 0.0389375, &quot;top&quot;: 0.32899999999999996, &quot;right&quot;: 0.428328125, &quot;bottom&quot;: 0.7398333333333333}, &quot;confidence&quot;: null}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "dataset": "jxu124/refcoco",
  "group": "coco:532439",
  "label_method": "original_human_annotations",
  "source_image_id": 532439,
  "provenance": {
    "repository": "jxu124/refcoco",
    "revision": "9fba8200c5326e996f789191f095bd464ef1d09e",
    "source_split": "train",
    "annotation_id": 584422,
    "sentence_id": 12330,
    "image": {
      "license": 3,
      "file_name": "COCO_train2014_000000532439.jpg",
      "coco_url": "http://mscoco.org/images/532439",
      "height": 480,
      "width": 640,
      "date_captured": "2013-11-18 01:23:31",
      "flickr_url": "http://farm6.staticflickr.com/5018/5456221590_d8b10a1f4d_z.jpg",
      "id": 532439
    },
    "original_xywh": [
      24.92,
      157.92,
      249.21,
      197.2
    ]
  },
  "id": "278a1c49f2297ea80280dfa0b526e4e7b71c9922be663da60e0b88c9c6e1c138",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "single_box_grounding",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 332,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "fc9a80afcb850027117a4c3372dfafb85080afd8bec2590c0ce753cb2ccb09a5",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "fc9a80afcb850027117a4c3372dfafb85080afd8bec2590c0ce753cb2ccb09a5",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "fc9a80afcb850027117a4c3372dfafb85080afd8bec2590c0ce753cb2ccb09a5",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "fc9a80afcb850027117a4c3372dfafb85080afd8bec2590c0ce753cb2ccb09a5",
    "supervision_sha256": "25cbc338e6adfa862b5edf58210676d0e2b9c46489a6e236c4d436cc13713990",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "fc9a80afcb850027117a4c3372dfafb85080afd8bec2590c0ce753cb2ccb09a5",
    "supervision_sha256": "25cbc338e6adfa862b5edf58210676d0e2b9c46489a6e236c4d436cc13713990",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": [
      "__laya_media_image_0__",
      ""
    ],
    "questions": {
      "ground": {
        "type": "box",
        "instructions": "left e"
      }
    },
    "assets": {
      "__laya_media_image_0__": {
        "type": "image",
        "part": "__laya_media_image_0__"
      }
    }
  },
  "expected": {
    "ground": {
      "type": "box",
      "box": {
        "left": 0.0389375,
        "top": 0.32899999999999996,
        "right": 0.428328125,
        "bottom": 0.7398333333333333
      },
      "confidence": null
    }
  },
  "media_files": {
    "__laya_media_image_0__": "../../media/grounding/532439.jpg"
  }
}
```

</details>

</details>

<a name="video-examples"></a>

## Video

### Video · `choice`

<details markdown="1" id="io-video-11023" open>
<summary>Sample 1 · <code>CLEVRER</code></summary>

Training file line **11,023**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>decision-v4-supplement</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>CC0; original CLEVRER README</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What is the material of the object to collide with the red cube?</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/11023-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 5.12 s · 8 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/11023-1.mp4)

**Training target** <code>{&quot;expected&quot;: &quot;A&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "curation": {
    "already_in_prior_qualified_library": false,
    "component": "c2fcfcf6136e11c5d383b4e4671887f6c243793eec23d97f326a5dbdf5059be7",
    "evaluation_exposure": "source train-derived heldout; foundation exposure unknown; prior source families train-only",
    "reason": null,
    "split": "train",
    "version": 4
  },
  "dataset": "decision-v4-supplement",
  "group": "clevrer:video_09884",
  "id": "clevrer:video_09884:descriptive:0",
  "label_method": "original_published_annotation",
  "license": "CC0; original CLEVRER README",
  "provenance": {
    "native_letter_references_rendered": false,
    "native_options_preserved": true,
    "source_problem": "clevrer:video_09884:descriptive:0"
  },
  "skill": "video_attribute_reasoning",
  "source": "CLEVRER",
  "source_partition": "train",
  "quality": {
    "decision_task": "video_choice_decision",
    "supervision_tier": "native_annotation"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 695,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "1988853cef2a50f8247e0023900a7119462739c9ae3607cde4d51c751181212c",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "1988853cef2a50f8247e0023900a7119462739c9ae3607cde4d51c751181212c",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "1988853cef2a50f8247e0023900a7119462739c9ae3607cde4d51c751181212c",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "1988853cef2a50f8247e0023900a7119462739c9ae3607cde4d51c751181212c",
    "supervision_sha256": "7467a8ae07d88dd0bd7b8a528b0aece36e11f49563ca8b1092409bb1a67e5344",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "1988853cef2a50f8247e0023900a7119462739c9ae3607cde4d51c751181212c",
    "supervision_sha256": "7467a8ae07d88dd0bd7b8a528b0aece36e11f49563ca8b1092409bb1a67e5344",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "criteria": {
          "A": "metal",
          "B": "rubber"
        },
        "instructions": "What is the material of the object to collide with the red cube?",
        "type": "choice"
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 8
  },
  "expected": {
    "decision": "A"
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/v4/clevrer/video_09884.mp4"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-608171">
<summary>Sample 2 · <code>nextqa</code></summary>

Training file line **608,171**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>nextqa</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_annotation</code> |
| Recorded license | <code>Original NExT-QA/VidOR terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">what did the man do after he approached the kitchen counter?</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/608171-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 40.00 s · 8 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/608171-1.mp4)

**Training target** <code>{&quot;expected&quot;: &quot;1&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "nextqa:3536560404:8",
  "dataset": "nextqa",
  "source": "nextqa",
  "group": "3536560404",
  "paper": "https://arxiv.org/abs/2105.08276",
  "label_method": "original_annotation",
  "source_partition": "train",
  "family": "TN",
  "license": "Original NExT-QA/VidOR terms",
  "provenance": {
    "annotation": "official multiple-choice train/validation",
    "media": "1 fps re-encoded training video mirror"
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_count_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 1322,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "beecbf13f2b508d7633408fe5a4299c9d248b6d398c4968919a652efd8ebb335",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "beecbf13f2b508d7633408fe5a4299c9d248b6d398c4968919a652efd8ebb335",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "beecbf13f2b508d7633408fe5a4299c9d248b6d398c4968919a652efd8ebb335",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "beecbf13f2b508d7633408fe5a4299c9d248b6d398c4968919a652efd8ebb335",
    "supervision_sha256": "76c8b0d34d3f5d8208cfcbe334cd5b1bfe19283ae69a0895dcc62d6b57197713",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "beecbf13f2b508d7633408fe5a4299c9d248b6d398c4968919a652efd8ebb335",
    "supervision_sha256": "76c8b0d34d3f5d8208cfcbe334cd5b1bfe19283ae69a0895dcc62d6b57197713",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "what did the man do after he approached the kitchen counter?",
        "criteria": {
          "2": "eating",
          "4": "looked out",
          "1": "pick up paper",
          "3": "look at him",
          "0": "dance"
        }
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 8
  },
  "expected": {
    "decision": "1"
  },
  "option_orders": {
    "decision": [
      2,
      4,
      1,
      3,
      0
    ]
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/candidates/nextqa/d156d2f24c5e868a7e2645091ea5ed530653d291a768ff131eaccaf17913ed53.mp4"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-14219">
<summary>Sample 3 · <code>CLEVRER</code></summary>

Training file line **14,219**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>decision-v4-supplement</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>CC0; original CLEVRER README</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">What material is the stationary gray object when the video ends?</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/io-examples/video/14219-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 5.12 s · 8 sampled frames, `video_audio=false` · [Open clip](assets/io-examples/video/14219-1.mp4)

**Training target** <code>{&quot;expected&quot;: &quot;A&quot;}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "curation": {
    "already_in_prior_qualified_library": false,
    "component": "c2c8078e871cb7d136ca0f683bcf1689ec12ff16b46dfbed22ad4cb120e670aa",
    "evaluation_exposure": "source train-derived heldout; foundation exposure unknown; prior source families train-only",
    "reason": null,
    "split": "train",
    "version": 4
  },
  "dataset": "decision-v4-supplement",
  "group": "clevrer:video_06890",
  "id": "clevrer:video_06890:descriptive:6",
  "label_method": "original_published_annotation",
  "license": "CC0; original CLEVRER README",
  "provenance": {
    "native_letter_references_rendered": false,
    "native_options_preserved": true,
    "source_problem": "clevrer:video_06890:descriptive:6"
  },
  "skill": "video_attribute_reasoning",
  "source": "CLEVRER",
  "source_partition": "train",
  "quality": {
    "decision_task": "video_choice_decision",
    "supervision_tier": "native_annotation"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 693,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "72aaf1d4cb36f18e0350abf0cb6261ba6222fa2e09771c6bedf28ca7ac854154",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "72aaf1d4cb36f18e0350abf0cb6261ba6222fa2e09771c6bedf28ca7ac854154",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "72aaf1d4cb36f18e0350abf0cb6261ba6222fa2e09771c6bedf28ca7ac854154",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "72aaf1d4cb36f18e0350abf0cb6261ba6222fa2e09771c6bedf28ca7ac854154",
    "supervision_sha256": "7467a8ae07d88dd0bd7b8a528b0aece36e11f49563ca8b1092409bb1a67e5344",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "72aaf1d4cb36f18e0350abf0cb6261ba6222fa2e09771c6bedf28ca7ac854154",
    "supervision_sha256": "7467a8ae07d88dd0bd7b8a528b0aece36e11f49563ca8b1092409bb1a67e5344",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "criteria": {
          "A": "metal",
          "B": "rubber"
        },
        "instructions": "What material is the stationary gray object when the video ends?",
        "type": "choice"
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 8
  },
  "expected": {
    "decision": "A"
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/v4/clevrer/video_06890.mp4"
  }
}
```

</details>

</details>

### Video · `noul`

<details markdown="1" id="io-video-1464800" open>
<summary>Sample 1 · <code>ssv2:native-action-verification</code></summary>

Training file line **1,464,800**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>ssv2</code> |
| Upstream source | <code>ssv2</code> |
| Source partition | <code>train</code> |
| Label method | <code>deterministic_projection_of_original_annotation</code> |
| Recorded license | <code>Qualcomm/20BN Something-Something research terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Is the primary action in the video described by this phrase? holding something</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/1464800-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 2.50 s · 4 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/1464800-1.mp4)

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "v5-ssv2:166017:verify:0edbab6b16d59191",
  "dataset": "ssv2",
  "source": "ssv2:native-action-verification",
  "group": "166017",
  "paper": "https://arxiv.org/abs/1706.04261",
  "label_method": "deterministic_projection_of_original_annotation",
  "class_label": "Holding something",
  "source_partition": "train",
  "license": "Qualcomm/20BN Something-Something research terms",
  "skill": "video_noul_decision",
  "quality": {
    "decision_task": "video_noul_decision",
    "supervision_tier": "native_annotation"
  },
  "provenance": {
    "source_record": "ssv2:166017",
    "source_repository": "ssv2",
    "native_partition": "train",
    "transformation": "Binary verification derived from the original annotated action or answer."
  },
  "selection_v5": {
    "origin": "published",
    "input_fingerprint": "1ab631f2ce6f546d17e96614c0ac5980d91567ee",
    "inherited_v4": false,
    "audio": false
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Is the primary action in the video described by this phrase? holding something"
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 4
  },
  "expected": {
    "decision": true
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/native-candidate-set/ssv2/a43cdb01835da9bfe7cd1d2c80ebac0160abf1ce90d42005f4ddfb1d28adb20d.webm"
  },
  "training_admission": {
    "processor": "models/pretrained/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 3392,
    "estimated": true,
    "basis": "Qwen tokenizer and conservative 4-frame/pixel budget"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-748653">
<summary>Sample 2 · <code>CLEVRER</code></summary>

Training file line **748,653**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>decision-v4-supplement</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>CC0; original CLEVRER README</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Are there any moving metal objects when the video ends?</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/748653-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 5.12 s · 8 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/748653-1.mp4)

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "curation": {
    "already_in_prior_qualified_library": false,
    "component": "ef5c2b3459299f886c776fb4f7823ac7c2a20c59512b40765e7666ee02c45760",
    "evaluation_exposure": "source train-derived heldout; foundation exposure unknown; prior source families train-only",
    "reason": null,
    "split": "train",
    "version": 4
  },
  "dataset": "decision-v4-supplement",
  "group": "clevrer:video_07868",
  "id": "clevrer:video_07868:descriptive:10",
  "label_method": "original_published_annotation",
  "license": "CC0; original CLEVRER README",
  "provenance": {
    "native_letter_references_rendered": false,
    "native_options_preserved": true,
    "source_problem": "clevrer:video_07868:descriptive:10"
  },
  "skill": "video_descriptive",
  "source": "CLEVRER",
  "source_partition": "train",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_noul_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 707,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "4557bbe505b7bcb51e3dafe2d57bff3362ee34f8bd9126fe026492ae76bf43a9",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "4557bbe505b7bcb51e3dafe2d57bff3362ee34f8bd9126fe026492ae76bf43a9",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "4557bbe505b7bcb51e3dafe2d57bff3362ee34f8bd9126fe026492ae76bf43a9",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "4557bbe505b7bcb51e3dafe2d57bff3362ee34f8bd9126fe026492ae76bf43a9",
    "supervision_sha256": "838b7e6bcd7f866f234b2f81c3d3935f094f8e99d377b37e95edc75d7baa2d86",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "4557bbe505b7bcb51e3dafe2d57bff3362ee34f8bd9126fe026492ae76bf43a9",
    "supervision_sha256": "838b7e6bcd7f866f234b2f81c3d3935f094f8e99d377b37e95edc75d7baa2d86",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "instructions": "Are there any moving metal objects when the video ends?",
        "type": "noul"
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 8
  },
  "expected": {
    "decision": true
  },
  "option_orders": {
    "decision": [
      1,
      0
    ]
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/v4/clevrer/video_07868.mp4"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-410550">
<summary>Sample 3 · <code>ucf101-full</code></summary>

Training file line **410,550**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>ucf101-full</code> |
| Source partition | <code>source_group_resplit</code> |
| Label method | <code>original_annotation</code> |
| Recorded license | <code>Original UCF101 research terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Which main action is performed in the clip? Is it push ups?</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/410550-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 3.36 s · 4 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/410550-1.mp4)

**Training target** <code>{&quot;expected&quot;: true}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "ucf101-full:v_PushUps_g08_c02.avi",
  "dataset": "ucf101-full",
  "source": "ucf101-full",
  "group": "PushUps:g08",
  "paper": null,
  "label_method": "original_annotation",
  "class_label": "PushUps",
  "source_partition": "source_group_resplit",
  "license": "Original UCF101 research terms",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_noul_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 254,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "3719b02ec865e05c2b63e10471f0873940f957deeb6bbf309ab7b9af3de3dde3",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "3719b02ec865e05c2b63e10471f0873940f957deeb6bbf309ab7b9af3de3dde3",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "3719b02ec865e05c2b63e10471f0873940f957deeb6bbf309ab7b9af3de3dde3",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "3719b02ec865e05c2b63e10471f0873940f957deeb6bbf309ab7b9af3de3dde3",
    "supervision_sha256": "838b7e6bcd7f866f234b2f81c3d3935f094f8e99d377b37e95edc75d7baa2d86",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "3719b02ec865e05c2b63e10471f0873940f957deeb6bbf309ab7b9af3de3dde3",
    "supervision_sha256": "838b7e6bcd7f866f234b2f81c3d3935f094f8e99d377b37e95edc75d7baa2d86",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "type": "noul",
        "instructions": "Which main action is performed in the clip? Is it push ups?"
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 4
  },
  "expected": {
    "decision": true
  },
  "option_orders": {
    "decision": [
      1,
      0
    ]
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/candidates/ucf101/8ee4dff40ea789ab0763e4e9fe4fa2b1c36adf3f7808e6932f7620da891e3e64.avi"
  }
}
```

</details>

</details>

### Video · `score`

<details markdown="1" id="io-video-259275" open>
<summary>Sample 1 · <code>TIGER-Lab/VideoFeedback:annotated</code></summary>

Training file line **259,275**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>TIGER-Lab/VideoFeedback:annotated</code> |
| Upstream source | <code>TIGER-Lab/VideoFeedback</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>apache-2.0 annotations; original component video provenance retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Assess dynamic degree (degree of dynamic change in the video) using the original VideoFeedback 1–4 scale. Judge the visible video; use the generation prompt where relevant.</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/259275-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 3.00 s · 16 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/259275-1.mp4)

**Training target** <code>{&quot;expected&quot;: 2}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "videofeedback:0003567:dynamic degree",
  "dataset": "TIGER-Lab/VideoFeedback:annotated",
  "source": "TIGER-Lab/VideoFeedback:annotated",
  "source_partition": "train",
  "group": "videofeedback:0003567",
  "skill": "video_dynamic_degree_decision",
  "label_method": "original_published_native_annotation",
  "license": "apache-2.0 annotations; original component video provenance retained",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_dynamic_degree_decision",
    "native_target_unchanged": false,
    "target_derivation": "Bijective 1-based human score to zero-based criterion index"
  },
  "provenance": {
    "source_repository": "TIGER-Lab/VideoFeedback",
    "source_revision": "4557cb71595098e68790bb35253225c2fe797dcf",
    "native_id": "0003567",
    "native_dimension": "dynamic degree",
    "native_rating": 3,
    "native_video_url": "https://huggingface.co/datasets/hexuan21/VideoFeedback-videos-mp4/resolve/main/0/0003567.mp4",
    "native_prompt": "Ally McBeal eating a pizza really fast  ",
    "source_subset": "annotated",
    "transformation": "Original published human rating 1..4 maps bijectively to ordered index 0..3. No label, example scores or assistant grading conversation is in model input. Sixteen chronological video frames are sampled by the native processor; source annotators used 8–24 frames.",
    "native_partition": "train"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 4049,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "9be1f28c74d424b02e7b04554bfa8abe0dba6aaf6e63c7c46971c9ec8fdd6455",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "9be1f28c74d424b02e7b04554bfa8abe0dba6aaf6e63c7c46971c9ec8fdd6455",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "9be1f28c74d424b02e7b04554bfa8abe0dba6aaf6e63c7c46971c9ec8fdd6455",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "9be1f28c74d424b02e7b04554bfa8abe0dba6aaf6e63c7c46971c9ec8fdd6455",
    "supervision_sha256": "12bf612bf6e015e3ef54b6e8ce9d2d3fba7da6e11816e1dc66fab75c3b2d63da",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "9be1f28c74d424b02e7b04554bfa8abe0dba6aaf6e63c7c46971c9ec8fdd6455",
    "supervision_sha256": "12bf612bf6e015e3ef54b6e8ce9d2d3fba7da6e11816e1dc66fab75c3b2d63da",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "{\"generation_prompt\": \"Ally McBeal eating a pizza really fast  \"}",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "Assess dynamic degree (degree of dynamic change in the video) using the original VideoFeedback 1–4 scale. Judge the visible video; use the generation prompt where relevant.",
        "criteria": [
          "1: Bad",
          "2: Average",
          "3: Good",
          "4: Real or perfect"
        ]
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 16
  },
  "expected": {
    "decision": 2
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v3/media-videofeedback/train/0003567.mp4"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-1108835">
<summary>Sample 2 · <code>MMSP/KoNViD-1k:native-mos</code></summary>

Training file line **1,108,835**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>MMSP/KoNViD-1k:native-mos</code> |
| Upstream source | <code>shuoxing/KoNViD_1k_videos</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>KoNViD-1k research release; original YFCC100M component Creative Commons terms</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Assess overall perceptual video quality on the original human 1-to-5 scale.</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/1108835-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 8.04 s · 16 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/1108835-1.mp4)

**Training target** <code>{&quot;expected&quot;: 2.3}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "konvid-mos:7700672030",
  "dataset": "MMSP/KoNViD-1k:native-mos",
  "source": "MMSP/KoNViD-1k:native-mos",
  "source_partition": "train",
  "group": "konvid-video:7700672030",
  "skill": "video_score_decision",
  "label_method": "original_published_native_annotation",
  "license": "KoNViD-1k research release; original YFCC100M component Creative Commons terms",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_score_decision",
    "native_target_unchanged": false
  },
  "provenance": {
    "source_repository": "shuoxing/KoNViD_1k_videos",
    "source_revision": "f78418908e095639c815c5b75700dab5cfe0b128",
    "native_partition": "unsplit",
    "native_id": "7700672030",
    "native_mos": 3.3,
    "transformation": "Original fractional human mean opinion score maps linearly from 1..5 to zero-based 0..4; never rounded. Original video bytes retained.",
    "native_video_sha256": "d2eb91e1e6696df4fc1fda6123f4cac110cb9f553327822d883f08e312b4af40",
    "labels_sha256": "0f738fd2831aab3eb8c9bac08fa79bb782ec9ea767866753b77e3515150333c5",
    "independent_score_table_sha256": "ffbe3424c3662309c8dfaea61d395b76a1d393fbfde02c09341b172f19399210",
    "independent_score_max_error": 0.0001,
    "video_mirror_repository": "shuoxing/KoNViD_1k_videos",
    "video_mirror_revision": "f78418908e095639c815c5b75700dab5cfe0b128",
    "original_publisher_url": "https://database.mmsp-kn.de/konvid-1k-database.html",
    "source_transport_scope": "Pinned HF video mirror, no local re-encoding. Mirror LFS SHA256 verified; official publisher archive byte identity was not independently checked. Two published method score tables independently agree on native clip IDs and MOS."
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 4266,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v33": {
    "semantic_sha256": "9abe0a7a3e79d2428cabace3a28d2d13b8117a7c735403b9154989ada6087369",
    "retained_v32": false,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "9abe0a7a3e79d2428cabace3a28d2d13b8117a7c735403b9154989ada6087369",
    "supervision_sha256": "b6c1ccfb5465878993751e15f44a016c291f0257ae16b547bb7b5d6636dd24d2",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "9abe0a7a3e79d2428cabace3a28d2d13b8117a7c735403b9154989ada6087369",
    "supervision_sha256": "b6c1ccfb5465878993751e15f44a016c291f0257ae16b547bb7b5d6636dd24d2",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "Assess overall perceptual video quality on the original human 1-to-5 scale.",
        "criteria": [
          "1: Bad",
          "2: Poor",
          "3: Fair",
          "4: Good",
          "5: Excellent"
        ]
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 16
  },
  "expected": {
    "decision": 2.3
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v33-minimum/media/konvid-1k/7700672030.mp4"
  }
}
```

</details>

</details>

<details markdown="1" id="io-video-183017">
<summary>Sample 3 · <code>TIGER-Lab/VideoFeedback:annotated</code></summary>

Training file line **183,017**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>TIGER-Lab/VideoFeedback:annotated</code> |
| Upstream source | <code>TIGER-Lab/VideoFeedback</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_native_annotation</code> |
| Recorded license | <code>apache-2.0 annotations; original component video provenance retained</code> |

**Question** <code>request.questions[&quot;decision&quot;]</code>

<p dir="auto">Assess visual quality (image clarity, resolution, brightness and color) using the original VideoFeedback 1–4 scale. Judge the visible video; use the generation prompt where relevant.</p>

<video controls preload="none" playsinline width="640" style="max-width:100%;height:auto" aria-label="Input video" src="assets/training-examples/video/183017-1.mp4"></video>

Input video · <code>__laya_media_video_0__</code> · 3.00 s · 16 sampled frames, `video_audio=false` · [Open clip](assets/training-examples/video/183017-1.mp4)

**Training target** <code>{&quot;expected&quot;: 2}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "videofeedback:0000409:visual quality",
  "dataset": "TIGER-Lab/VideoFeedback:annotated",
  "source": "TIGER-Lab/VideoFeedback:annotated",
  "source_partition": "train",
  "group": "videofeedback:0000409",
  "skill": "video_visual_quality_decision",
  "label_method": "original_published_native_annotation",
  "license": "apache-2.0 annotations; original component video provenance retained",
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "video_visual_quality_decision",
    "native_target_unchanged": false,
    "target_derivation": "Bijective 1-based human score to zero-based criterion index"
  },
  "provenance": {
    "source_repository": "TIGER-Lab/VideoFeedback",
    "source_revision": "4557cb71595098e68790bb35253225c2fe797dcf",
    "native_id": "0000409",
    "native_dimension": "visual quality",
    "native_rating": 3,
    "native_video_url": "https://huggingface.co/datasets/hexuan21/VideoFeedback-videos-mp4/resolve/main/0/0000409.mp4",
    "native_prompt": "the orange transforms into a rabbit  ",
    "source_subset": "annotated",
    "transformation": "Original published human rating 1..4 maps bijectively to ordered index 0..3. No label, example scores or assistant grading conversation is in model input. Sixteen chronological video frames are sampled by the native processor; source annotators used 8–24 frames.",
    "native_partition": "train"
  },
  "training_admission": {
    "processor": "models/Qwen3.5-4B",
    "max_len": 16384,
    "tokens": 4046,
    "basis": "Immutable admitted candidate index, source fingerprints verified"
  },
  "selection_v31": {
    "semantic_sha256": "dc8e97f2d3cb4184b36f724a95b6ef94f614bddff77897ff132990257ca6cc30",
    "prior_v3": true,
    "policy": "coverage_first_native_labels"
  },
  "selection_v32": {
    "semantic_sha256": "dc8e97f2d3cb4184b36f724a95b6ef94f614bddff77897ff132990257ca6cc30",
    "retained_v31": true,
    "policy": "fixed_size_test_guided_native_labels"
  },
  "selection_v33": {
    "semantic_sha256": "dc8e97f2d3cb4184b36f724a95b6ef94f614bddff77897ff132990257ca6cc30",
    "retained_v32": true,
    "policy": "post_admission_modality_task_minimum_1024"
  },
  "selection_v34": {
    "semantic_sha256": "dc8e97f2d3cb4184b36f724a95b6ef94f614bddff77897ff132990257ca6cc30",
    "supervision_sha256": "12bf612bf6e015e3ef54b6e8ce9d2d3fba7da6e11816e1dc66fab75c3b2d63da",
    "retained_v33": true,
    "profile": "quality_only_current_ratio",
    "policy": "quality_guard_v2_fixed_cell_quotas_task_floor_1024"
  },
  "selection_v4": {
    "semantic_sha256": "dc8e97f2d3cb4184b36f724a95b6ef94f614bddff77897ff132990257ca6cc30",
    "supervision_sha256": "12bf612bf6e015e3ef54b6e8ce9d2d3fba7da6e11816e1dc66fab75c3b2d63da",
    "retained_v34": true,
    "profile": "conservative_restore",
    "policy": "v34_minimum_change_quality_guard_v2"
  },
  "request": {
    "model": "multimodal",
    "state": "{\"generation_prompt\": \"the orange transforms into a rabbit  \"}",
    "questions": {
      "decision": {
        "type": "score",
        "instructions": "Assess visual quality (image clarity, resolution, brightness and color) using the original VideoFeedback 1–4 scale. Judge the visible video; use the generation prompt where relevant.",
        "criteria": [
          "1: Bad",
          "2: Average",
          "3: Good",
          "4: Real or perfect"
        ]
      }
    },
    "video": {
      "part": "__laya_media_video_0__"
    },
    "video_audio": false,
    "video_frames": 16
  },
  "expected": {
    "decision": 2
  },
  "media_files": {
    "__laya_media_video_0__": "../../media/shared-inputs/_preparation/qwen-filtered-v3/media-videofeedback/train/0000409.mp4"
  }
}
```

</details>

</details>

<a name="gemma-audio"></a>

## Gemma audio examples

These nine rows come from `open-jev-omni-gemma-filtered/native/train.jsonl`. See `state.text` for text context supplied with the audio.

### Audio · `choice`

<details markdown="1" id="io-audio-908931" open>
<summary>Sample 1 · <code>audio-jev:next_speaker</code></summary>

Training file line **908,931**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>audio-jev-rlcd-v1</code> |
| Upstream dataset | AMI Meeting Corpus |
| Upstream repository | <code>diarizers-community/ami</code> |
| Source partition | <code>train</code> |
| Label method | <code>observed_future_speaker_transition_not_semantic_turn_completion</code> |
| Recorded license | <code>https://creativecommons.org/licenses/by/4.0/</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Predict who will next begin speaking within 2 seconds after this audio ends. Number people by the order their distinct voices first appear in this audio window.</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/908931-1.flac"></audio>

Input audio · <code>state.audio</code> · 8.00 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/908931-1.flac)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;new_speaker&quot;: 0.0, &quot;none&quot;: 0.0, &quot;speaker_1&quot;: 1.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "audio-jev:rlcd-ami-ES2013b-0132ddccdc9d1770deea-next_speaker",
  "dataset": "audio-jev-rlcd-v1",
  "source": "audio-jev:next_speaker",
  "group": "eaacd79415e158d0fb97baab9414332ee68ee3ac6b4662d1cbd124521b84a034",
  "leakage_groups": [
    "ami:participant:FEE049",
    "ami:participant:FEE050",
    "ami:participant:FEE051",
    "ami:participant:FEE052",
    "ami:session:ES2013"
  ],
  "family": "next_speaker",
  "state": {
    "text": "",
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/audio-traces/audio-jev/36f72196a0a02f20c6c1292d29dc6862193ecb21a2d28f8863a3306c269c97b6.flac"
  },
  "questions": {
    "decision": {
      "type": "choice",
      "instructions": "Predict who will next begin speaking within 2 seconds after this audio ends. Number people by the order their distinct voices first appear in this audio window.",
      "criteria": {
        "speaker_1": "The person whose voice is heard as distinct speaker 1 in this audio, ordered by first appearance",
        "new_speaker": "A person whose voice has not yet been heard in this audio window",
        "none": "Nobody begins speaking during the next 2 seconds"
      },
      "option_order": [
        1,
        0,
        2
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "new_speaker": 0.0,
        "none": 0.0,
        "speaker_1": 1.0
      }
    }
  },
  "source_partition": "train",
  "provenance": {
    "annotation_cutoff_seconds": 750.19,
    "annotation_kind": "observed_future_speaker_transition_not_semantic_turn_completion",
    "annotation_start_seconds": 742.19,
    "attribution": "AMI Meeting Corpus, Carletta et al. (2005)",
    "audio_id": "rlcd-ami-ES2013b-0132ddccdc9d1770deea",
    "audio_sha256": "3543c6e8ec842609950a942c18328d85842cfac41097d3e13b03876097795e5a",
    "creator": "AMI Consortium",
    "dataset": "AMI Meeting Corpus",
    "future_label_horizon_seconds": 2.0,
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "lineage_groups": [
      "ami:participant:FEE049",
      "ami:participant:FEE050",
      "ami:participant:FEE051",
      "ami:participant:FEE052",
      "ami:session:ES2013"
    ],
    "modifications": "Physically cropped to observed prefix; downmixed mono; PCM16 FLAC",
    "partition": "train",
    "population_calibration_claim": false,
    "repository": "diarizers-community/ami",
    "revision": "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "source_audio_sha256": "f8c40350ee03aedd0c85c742bb8e2d8052ce384fc6c1b97924d49d0140347815",
    "source_cutoff_seconds": 750.19,
    "source_first_frame": 11875040,
    "source_id": "ES2013b",
    "source_sample_rate": 16000,
    "source_start_seconds": 742.19,
    "source_stop_frame": 12003040,
    "source_url": "https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "split_group": "eaacd79415e158d0fb97baab9414332ee68ee3ac6b4662d1cbd124521b84a034",
    "synthetic": false,
    "window_sampling": "deterministic_round_robin_count_activity_duration_strata"
  },
  "license": "https://creativecommons.org/licenses/by/4.0/",
  "media_sha256": "3543c6e8ec842609950a942c18328d85842cfac41097d3e13b03876097795e5a",
  "class_label": "audio-jev:next_speaker:speaker_1",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_speaker_turn_prediction",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "688a1505e943521f4697290027953a89c1ad88f704b9fc63359782d153adf7ff",
  "training_admission": {
    "tokens": 332,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-1349346">
<summary>Sample 2 · <code>inclusionAI/AudioMCQ</code></summary>

Training file line **1,349,346**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>decision-v5-new</code> |
| Source partition | <code>train</code> |
| Label method | <code>native_published_StrongAC_answer</code> |
| Recorded license | <code>Upstream AudioMCQ and original per-asset terms</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">When does the sound end in the audio clip?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/1349346-1.mp3"></audio>

Input audio · <code>state.audio</code> · 20.70 s · 32,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/1349346-1.mp3)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;A&quot;: 0.0, &quot;B&quot;: 0.0, &quot;C&quot;: 0.0, &quot;D&quot;: 1.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "curation": {
    "component": "5782ecf05d763b867fea0beecfcba329700788bf264ff02b1c0c9cd36ca95254",
    "independence": "Optimization only",
    "split": "train",
    "version": 5
  },
  "dataset": "decision-v5-new",
  "fresh_partition": "audio_train_only",
  "gold": {
    "decision": {
      "probabilities": {
        "A": 0.0,
        "B": 0.0,
        "C": 0.0,
        "D": 1.0
      }
    }
  },
  "group": "audio-pcm:7879ca9ba175d7067dfec85b6decfbaeeec4e88ee4f3897db2a7314761b57548",
  "id": "audiomcq-v5:7abdbf61f5d1f1bfaef98a4c5b8c987ede18284744d8b092afa336c07183d341",
  "label_method": "native_published_StrongAC_answer",
  "leakage_groups": [
    "audio-pcm:7879ca9ba175d7067dfec85b6decfbaeeec4e88ee4f3897db2a7314761b57548",
    "freesound:577300"
  ],
  "license": "Upstream AudioMCQ and original per-asset terms",
  "provenance": {
    "attribution": {
      "audio_path": "Tacos/577300.mp3",
      "checked_date": "2026-10-23",
      "creator": "TRP",
      "freesound_id": "577300",
      "license_url": "http://creativecommons.org/publicdomain/zero/1.0/",
      "local_audio_sha256": "a4a2fef903479c8c8cdb945913c26b4b12a82701fd69f9f3a1b7d941c5a7af3c",
      "match_method": "exact_filename_unique_match",
      "source_url": "https://freesound.org/people/TRP/sounds/577300/",
      "upstream_audio_bytes_verified": "no",
      "upstream_filename": "577300.mp3",
      "upstream_metadata_url": "https://zenodo.org/api/records/15379789/files/metadata.csv/content",
      "upstream_segment": "[0.609, 21.243] seconds"
    },
    "audio_contribution": "strong",
    "full_duration_seconds": 20.63421875,
    "media_transform": "original encoded bytes",
    "native_audio_path": "tacos_audios/577300.mp3",
    "native_cot_excluded_from_input": true,
    "native_letter_references_rendered": false,
    "native_options_preserved": true,
    "pcm_sha256": "7879ca9ba175d7067dfec85b6decfbaeeec4e88ee4f3897db2a7314761b57548",
    "source_member": "AudioMCQ_TACOS.jsonl",
    "source_problem": "audiomcq-v5:7abdbf61f5d1f1bfaef98a4c5b8c987ede18284744d8b092afa336c07183d341",
    "source_repository": "inclusionAI/AudioMCQ",
    "source_revision": "d1784ae171ea44353f7484916bd32f1b71ea0d0b"
  },
  "questions": {
    "decision": {
      "criteria": {
        "A": "25.9s",
        "B": "10.5s",
        "C": "15.7s",
        "D": "20.6s"
      },
      "instructions": "When does the sound end in the audio clip?",
      "type": "choice",
      "option_order": [
        3,
        2,
        0,
        1
      ]
    }
  },
  "skill": "audio_temporal:TACOS",
  "source": "inclusionAI/AudioMCQ",
  "source_partition": "train",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/v4/audiomcq/78/7879ca9ba175d7067dfec85b6decfbaeeec4e88ee4f3897db2a7314761b57548.mp3",
    "text": ""
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_temporal_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "b565043ba904c5b0479d386c3c2d0e10721b849b79ab69ce91b4b6a35473f344",
  "training_admission": {
    "tokens": 607,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-538331">
<summary>Sample 3 · <code>speech-commands</code></summary>

Training file line **538,331**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>speech-commands</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_annotation</code> |
| Recorded license | <code>CC BY 4.0</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Which command word is spoken in this recording?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/538331-1.wav"></audio>

Input audio · <code>state.audio</code> · 1.00 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/538331-1.wav)

**Training target** <code>off</code> at probability 1. See <code>gold.decision</code> for the full distribution.

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "speech-commands:0d6d7360:off:0d6d7360_nohash_4.wav",
  "dataset": "speech-commands",
  "source": "speech-commands",
  "group": "0d6d7360",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/native-candidate-set/speech-commands/a349255f4279b1158a3af96cbc1a37d54cf3575e9d230dc54ba13f2182c71340.wav",
    "text": ""
  },
  "questions": {
    "decision": {
      "type": "choice",
      "instructions": "Which command word is spoken in this recording?",
      "criteria": {
        "go": "go",
        "left": "left",
        "bed": "bed",
        "seven": "seven",
        "eight": "eight",
        "follow": "follow",
        "visual": "visual",
        "house": "house",
        "learn": "learn",
        "two": "two",
        "down": "down",
        "cat": "cat",
        "off": "off",
        "wow": "wow",
        "four": "four",
        "happy": "happy",
        "marvin": "marvin",
        "five": "five",
        "right": "right",
        "bird": "bird"
      },
      "option_order": [
        10,
        3,
        9,
        17,
        6,
        15,
        7,
        2,
        19,
        4,
        13,
        11,
        1,
        5,
        18,
        12,
        14,
        8,
        0,
        16
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "go": 0.0,
        "left": 0.0,
        "bed": 0.0,
        "seven": 0.0,
        "eight": 0.0,
        "follow": 0.0,
        "visual": 0.0,
        "house": 0.0,
        "learn": 0.0,
        "two": 0.0,
        "down": 0.0,
        "cat": 0.0,
        "off": 1.0,
        "wow": 0.0,
        "four": 0.0,
        "happy": 0.0,
        "marvin": 0.0,
        "five": 0.0,
        "right": 0.0,
        "bird": 0.0
      }
    }
  },
  "paper": "https://arxiv.org/abs/1804.03209",
  "label_method": "original_annotation",
  "class_label": "off",
  "source_partition": "train",
  "license": "CC BY 4.0",
  "leakage_groups": [
    "speech-commands:speaker:0d6d7360"
  ],
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_choice_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "2cb20c8411e7e53666c588d431ccdcf43ff6a9ff1e30ef5bfa172bd2ae676ece",
  "training_admission": {
    "tokens": 260,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

### Audio · `noul`

<details markdown="1" id="io-audio-230852" open>
<summary>Sample 1 · <code>audio-jev:speech_activity</code></summary>

Training file line **230,852**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>audio-jev-rlcd-v1</code> |
| Upstream dataset | AMI Meeting Corpus |
| Upstream repository | <code>diarizers-community/ami</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_diarization_intervals</code> |
| Recorded license | <code>https://creativecommons.org/licenses/by/4.0/</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Does any person speak in the final 200 milliseconds of this audio?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/230852-1.flac"></audio>

Input audio · <code>state.audio</code> · 8.00 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/230852-1.flac)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;false&quot;: 1.0, &quot;true&quot;: 0.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "audio-jev:rlcd-ami-ES2015b-f39a6b8f7c50a0593837-speech_activity",
  "dataset": "audio-jev-rlcd-v1",
  "source": "audio-jev:speech_activity",
  "group": "21c54951f342bef7579eac7de5ac68dbb36b3ba8bb602f082a873d3b64b18b5c",
  "leakage_groups": [
    "ami:participant:FEE057",
    "ami:participant:FEE058",
    "ami:participant:FEE059",
    "ami:participant:FEE060",
    "ami:session:ES2015"
  ],
  "family": "speech_activity",
  "state": {
    "text": "",
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/audio-traces/audio-jev/9a78f247557d10e0dc98ec6358a00bc17ad8d345226ce26eac866c8345cf4ea5.flac"
  },
  "questions": {
    "decision": {
      "type": "noul",
      "instructions": "Does any person speak in the final 200 milliseconds of this audio?",
      "option_order": [
        1,
        0
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "false": 1.0,
        "true": 0.0
      }
    }
  },
  "source_partition": "train",
  "provenance": {
    "annotation_cutoff_seconds": 14.0,
    "annotation_kind": "source_diarization_intervals",
    "annotation_start_seconds": 6.0,
    "attribution": "AMI Meeting Corpus, Carletta et al. (2005)",
    "audio_id": "rlcd-ami-ES2015b-f39a6b8f7c50a0593837",
    "audio_sha256": "d74896727f8c3b4e1778be82bfd82ca6b92dd09cdb09cb6504bd2ab4d6a2965e",
    "creator": "AMI Consortium",
    "dataset": "AMI Meeting Corpus",
    "future_label_horizon_seconds": 0.0,
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "lineage_groups": [
      "ami:participant:FEE057",
      "ami:participant:FEE058",
      "ami:participant:FEE059",
      "ami:participant:FEE060",
      "ami:session:ES2015"
    ],
    "modifications": "Physically cropped to observed prefix; downmixed mono; PCM16 FLAC",
    "partition": "train",
    "population_calibration_claim": false,
    "repository": "diarizers-community/ami",
    "revision": "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "source_audio_sha256": "d9345cd9e84c899646a0e5e7b85d1ef33d4e1b0d46b45274741d6cf77d5f9792",
    "source_cutoff_seconds": 14.0,
    "source_first_frame": 96000,
    "source_id": "ES2015b",
    "source_sample_rate": 16000,
    "source_start_seconds": 6.0,
    "source_stop_frame": 224000,
    "source_url": "https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "split_group": "21c54951f342bef7579eac7de5ac68dbb36b3ba8bb602f082a873d3b64b18b5c",
    "synthetic": false,
    "window_sampling": "deterministic_round_robin_count_activity_duration_strata"
  },
  "license": "https://creativecommons.org/licenses/by/4.0/",
  "media_sha256": "d74896727f8c3b4e1778be82bfd82ca6b92dd09cdb09cb6504bd2ab4d6a2965e",
  "class_label": "audio-jev:speech_activity:false",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_speech_presence_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "8020f2c3fbb8603f014f4decec62a729aef6f8e7c8751ef3a6fabd72556396c6",
  "training_admission": {
    "tokens": 278,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-316201">
<summary>Sample 2 · <code>fsd50k</code></summary>

Training file line **316,201**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>fsd50k</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_human_PP_PNP_vote_distribution</code> |
| Recorded license | <code>http://creativecommons.org/licenses/by/3.0/</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Is laughter a predominant sound in this recording?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/316201-1.wav"></audio>

Input audio · <code>state.audio</code> · 2.06 s · 44,100 Hz · 1 channel · [Open audio](assets/io-examples/audio/316201-1.wav)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;false&quot;: 0.0, &quot;true&quot;: 1.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "fsd50k:395407:dominant:/m/01j3sz",
  "dataset": "fsd50k",
  "source": "fsd50k",
  "group": "395407",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/candidates/fsd50k/98090246ead8d2194ccd95045661ed7ca2886e399ee99c887b6b69411017ca04.wav",
    "text": ""
  },
  "questions": {
    "decision": {
      "type": "noul",
      "instructions": "Is laughter a predominant sound in this recording?",
      "option_order": [
        0,
        1
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "false": 0.0,
        "true": 1.0
      }
    }
  },
  "paper": "https://arxiv.org/abs/2010.00475",
  "label_method": "original_human_PP_PNP_vote_distribution",
  "class_label": "Laughter:1",
  "leakage_groups": [
    "freesound:395407",
    "freesound_uploader:littlerainyseasons"
  ],
  "source_partition": "train",
  "license": "http://creativecommons.org/licenses/by/3.0/",
  "provenance": {
    "freesound_id": "395407",
    "uploader": "LittleRainySeasons",
    "codec": "original PCM WAV"
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_noul_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "f2d438075249b96d847a033c21071261fdc5253bf7681dc8fbe8c120f4963f9b",
  "training_admission": {
    "tokens": 123,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-780988">
<summary>Sample 3 · <code>speech-commands</code></summary>

Training file line **780,988**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>speech-commands</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_annotation</code> |
| Recorded license | <code>CC BY 4.0</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Which command word is spoken in this recording? Is it dog?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/780988-1.wav"></audio>

Input audio · <code>state.audio</code> · 1.00 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/780988-1.wav)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;false&quot;: 0.0, &quot;true&quot;: 1.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "speech-commands:98170b49:dog:98170b49_nohash_0.wav",
  "dataset": "speech-commands",
  "source": "speech-commands",
  "group": "98170b49",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/native-candidate-set/speech-commands/ee7ed6901471917dde18ab89f6daa1357a98376594f7ce36ddfc8043933cac06.wav",
    "text": ""
  },
  "questions": {
    "decision": {
      "type": "noul",
      "instructions": "Which command word is spoken in this recording? Is it dog?",
      "option_order": [
        1,
        0
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "false": 0.0,
        "true": 1.0
      }
    }
  },
  "paper": "https://arxiv.org/abs/1804.03209",
  "label_method": "original_annotation",
  "class_label": "dog",
  "source_partition": "train",
  "license": "CC BY 4.0",
  "leakage_groups": [
    "speech-commands:speaker:98170b49"
  ],
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_noul_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "9223ee565d9c3f0565f9d52f4974669a2bbc427c5394fdd500521b8445b78d29",
  "training_admission": {
    "tokens": 100,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

### Audio · `score`

<details markdown="1" id="io-audio-1244382" open>
<summary>Sample 1 · <code>audio-jev:speaker_count</code></summary>

Training file line **1,244,382**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>audio-jev-rlcd-v1</code> |
| Upstream dataset | AMI Meeting Corpus |
| Upstream repository | <code>diarizers-community/ami</code> |
| Source partition | <code>train</code> |
| Label method | <code>source_diarization_intervals</code> |
| Recorded license | <code>https://creativecommons.org/licenses/by/4.0/</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">How many distinct people are audibly speaking anywhere in this audio window? Count each person once, including people who spoke earlier but are silent at the end.</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/1244382-1.flac"></audio>

Input audio · <code>state.audio</code> · 16.00 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/1244382-1.flac)

**Training target** <code>4</code> at probability 1. See <code>gold.decision</code> for the full distribution.

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "audio-jev:rlcd-ami-ES2008b-9c095476614c0c1f288b-speaker_count",
  "dataset": "audio-jev-rlcd-v1",
  "source": "audio-jev:speaker_count",
  "group": "fee4fb8097bb286f7a5068676af24fbb075ac0c8361d376603a2f16bf6f099b7",
  "leakage_groups": [
    "ami:participant:FEE029",
    "ami:participant:FEE030",
    "ami:participant:FEE032",
    "ami:participant:MEE031",
    "ami:session:ES2008"
  ],
  "family": "speaker_count",
  "state": {
    "text": "",
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/audio-traces/audio-jev/a751edd8efeec60c67db7c29ce4c3e3b66289c6768de27fc094e5cd0dd50ab60.flac"
  },
  "questions": {
    "decision": {
      "type": "score",
      "instructions": "How many distinct people are audibly speaking anywhere in this audio window? Count each person once, including people who spoke earlier but are silent at the end.",
      "criteria": [
        "Exactly 0 distinct people speak within the audio window",
        "Exactly 1 distinct people speak within the audio window",
        "Exactly 2 distinct people speak within the audio window",
        "Exactly 3 distinct people speak within the audio window",
        "Exactly 4 distinct people speak within the audio window",
        "Exactly 5 distinct people speak within the audio window",
        "Exactly 6 distinct people speak within the audio window",
        "Exactly 7 distinct people speak within the audio window",
        "Exactly 8 distinct people speak within the audio window",
        "Exactly 9 distinct people speak within the audio window",
        "At least 10 distinct people speak within the audio window"
      ],
      "option_order": [
        5,
        10,
        1,
        9,
        0,
        3,
        8,
        7,
        2,
        4,
        6
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "0": 0.0,
        "1": 0.0,
        "2": 0.0,
        "3": 0.0,
        "4": 1.0,
        "5": 0.0,
        "6": 0.0,
        "7": 0.0,
        "8": 0.0,
        "9": 0.0,
        "10": 0.0
      }
    }
  },
  "source_partition": "train",
  "provenance": {
    "annotation_cutoff_seconds": 1880.0,
    "annotation_kind": "source_diarization_intervals",
    "annotation_start_seconds": 1864.0,
    "attribution": "AMI Meeting Corpus, Carletta et al. (2005)",
    "audio_id": "rlcd-ami-ES2008b-9c095476614c0c1f288b",
    "audio_sha256": "ab57493f4b0617c4319d41d2afd3221a8b846d51245c80252de3827cba37362c",
    "creator": "AMI Consortium",
    "dataset": "AMI Meeting Corpus",
    "future_label_horizon_seconds": 0.0,
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "lineage_groups": [
      "ami:participant:FEE029",
      "ami:participant:FEE030",
      "ami:participant:FEE032",
      "ami:participant:MEE031",
      "ami:session:ES2008"
    ],
    "modifications": "Physically cropped to observed prefix; downmixed mono; PCM16 FLAC",
    "partition": "train",
    "population_calibration_claim": false,
    "repository": "diarizers-community/ami",
    "revision": "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "source_audio_sha256": "3b6dc125af433c2751a77f0d6a9ec73e5c38f81ce5a3362edffbeb246f624f58",
    "source_cutoff_seconds": 1880.0,
    "source_first_frame": 29824000,
    "source_id": "ES2008b",
    "source_sample_rate": 16000,
    "source_start_seconds": 1864.0,
    "source_stop_frame": 30080000,
    "source_url": "https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0",
    "split_group": "fee4fb8097bb286f7a5068676af24fbb075ac0c8361d376603a2f16bf6f099b7",
    "synthetic": false,
    "window_sampling": "deterministic_round_robin_count_activity_duration_strata"
  },
  "license": "https://creativecommons.org/licenses/by/4.0/",
  "media_sha256": "ab57493f4b0617c4319d41d2afd3221a8b846d51245c80252de3827cba37362c",
  "class_label": "audio-jev:speaker_count:4",
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_count_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "6a55202104a305edda47e2110173ea10ba058e0cfc2859bfaf06c90a3d8f8374",
  "training_admission": {
    "tokens": 689,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-641382">
<summary>Sample 2 · <code>declare-lab/MELD</code></summary>

Training file line **641,382**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>decision-v4-supplement</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_published_annotation</code> |
| Recorded license | <code>GPL-3.0 dataset card; original Friends media source retained</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">What sentiment does the current speaker express in this utterance?</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/641382-1.flac"></audio>

Input audio · <code>state.audio</code> · 1.37 s · 16,000 Hz · 1 channel · [Open audio](assets/io-examples/audio/641382-1.flac)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;0&quot;: 1.0, &quot;1&quot;: 0.0, &quot;2&quot;: 0.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "curation": {
    "already_in_prior_qualified_library": false,
    "component": "3098ad1bf66affd6a85a8d9c8c808db931e5ff1c7a636ac0c22c29957457164d",
    "evaluation_exposure": "source train-derived heldout; foundation exposure unknown; prior source families train-only",
    "reason": null,
    "split": "train",
    "version": 4
  },
  "dataset": "decision-v4-supplement",
  "gold": {
    "decision": {
      "probabilities": {
        "0": 1.0,
        "1": 0.0,
        "2": 0.0
      }
    }
  },
  "group": "meld:season:5:episode:10",
  "id": "meld:dia10_utt1:sentiment",
  "input_modalities": [
    "text",
    "audio",
    "image"
  ],
  "label_method": "original_published_annotation",
  "leakage_groups": [
    "meld:season:5:episode:10"
  ],
  "license": "GPL-3.0 dataset card; original Friends media source retained",
  "provenance": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/v4/meld/dia10_utt1/audio.flac",
    "duration_seconds": 1.374,
    "frame_index": 16,
    "human_perceived_affect": true,
    "id": "dia10_utt1",
    "image": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/v4/meld/dia10_utt1/middle.png",
    "native_options_preserved": true,
    "original_archive": "MELD.Raw.tar.gz/train.tar.gz",
    "original_bytes": 335493,
    "original_video_sha256": "58b45695839db6ae6591fb5760e234a00596087dae13505af07fbd8724598ca1",
    "source_frames": 33,
    "source_member": "train_splits/dia10_utt1.mp4",
    "source_problem": "meld:dia10_utt1:sentiment",
    "source_repository": "declare-lab/MELD",
    "source_revision": "9abc51ee7903424ffb971297608aa6d3d0de3bfa",
    "transformation": "full original utterance -> mono 16k PCM16 FLAC; decoded middle frame -> <=384px PNG"
  },
  "questions": {
    "decision": {
      "criteria": [
        "negative",
        "neutral",
        "positive"
      ],
      "instructions": "What sentiment does the current speaker express in this utterance?",
      "type": "score",
      "option_order": [
        2,
        1,
        0
      ]
    }
  },
  "skill": "audiovisual_sentiment",
  "source": "declare-lab/MELD",
  "source_partition": "train",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/v4/meld/dia10_utt1/audio.flac",
    "image": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/v4/meld/dia10_utt1/middle.png",
    "text": "{\"preceding_utterances\": [{\"speaker\": \"Phoebe\", \"utterance\": \"Nobody!\"}], \"current_utterance\": \"Nobody respects the bucket!\", \"speaker\": \"Phoebe\"}"
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_affect_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "084332a6686478bb032a68d9f856ec8f827e14c6ea926100bb4504ea8a5a8a0e",
  "training_admission": {
    "tokens": 420,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>

<details markdown="1" id="io-audio-354163">
<summary>Sample 3 · <code>fsd50k</code></summary>

Training file line **354,163**

| Provenance field | Value |
| --- | --- |
| Dataset field | <code>fsd50k</code> |
| Source partition | <code>train</code> |
| Label method | <code>original_human_PP_PNP_vote_distribution</code> |
| Recorded license | <code>http://creativecommons.org/publicdomain/zero/1.0/</code> |

**Question** <code>questions[&quot;decision&quot;]</code>

<p dir="auto">Rate the audibility/prominence of chink and clink.</p>

<audio controls preload="none" aria-label="Input audio" src="assets/io-examples/audio/354163-1.wav"></audio>

Input audio · <code>state.audio</code> · 5.60 s · 44,100 Hz · 1 channel · [Open audio](assets/io-examples/audio/354163-1.wav)

**Training target** <code>{&quot;gold&quot;: {&quot;probabilities&quot;: {&quot;0&quot;: 0.0, &quot;1&quot;: 0.0, &quot;2&quot;: 1.0}}}</code>

<details markdown="1">
<summary>Complete JSON</summary>

```json
{
  "id": "fsd50k:406720:prominence:/m/07q7njn",
  "dataset": "fsd50k",
  "source": "fsd50k",
  "group": "406720",
  "state": {
    "audio": "/data2/home/jiapeng2/code/LLM/System1/laya/multimodal-data/media/candidates/fsd50k/e5078c29bfb5601ed81ebb5091f0a3f7fb7cc4c5b60dbe485cb9c5ef7d23de6f.wav",
    "text": ""
  },
  "questions": {
    "decision": {
      "type": "score",
      "instructions": "Rate the audibility/prominence of chink and clink.",
      "criteria": [
        "not audible",
        "audible but not predominant",
        "predominant sound"
      ],
      "option_order": [
        1,
        2,
        0
      ]
    }
  },
  "gold": {
    "decision": {
      "probabilities": {
        "0": 0.0,
        "1": 0.0,
        "2": 1.0
      }
    }
  },
  "paper": "https://arxiv.org/abs/2010.00475",
  "label_method": "original_human_PP_PNP_vote_distribution",
  "class_label": "Chink_and_clink",
  "leakage_groups": [
    "freesound:406720",
    "freesound_uploader:tlcolbe"
  ],
  "source_partition": "train",
  "license": "http://creativecommons.org/publicdomain/zero/1.0/",
  "provenance": {
    "freesound_id": "406720",
    "uploader": "tlcolbe",
    "codec": "original PCM WAV"
  },
  "training_augmentation": {
    "option_permutation_seed": 105,
    "canonical_targets_unchanged": true
  },
  "quality": {
    "supervision_tier": "native_annotation",
    "decision_task": "audio_score_decision",
    "native_target_unchanged": true,
    "parameter_range": "4B-32B consumer models",
    "model_context_admission": "not_applied",
    "supervision_is_not_verified_optimality": false
  },
  "admission_identity": "2b3a22ca13c9ecbac49810a66d6aeb77e5e250f90051d77f1e64e46f4c6c2f3c",
  "training_admission": {
    "tokens": 225,
    "max_len": 16384,
    "processor": "models/gemma-4-E2B-it"
  }
}
```

</details>

</details>
