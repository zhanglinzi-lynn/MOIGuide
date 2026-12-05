# Example inputs

Use `data1.json`, `data2.json`, or `data3.json` as the input to the demo. For example, run `python demo.py --data data/data2.json` from the repository root.

Each file uses schema version 1. The `platform` field contains the dataset label. User, discussion, and event identifiers have been replaced with aliases that are local to each file. Events are ordered by time in hours from that dataset's own origin.

| Field | Meaning |
| --- | --- |
| `id`, `user`, `thread` | Event, author, and discussion identifiers. |
| `time`, `kind` | Relative arrival time and type of interaction. |
| `parent`, `references`, `mentions` | Primary upstream event, typed upstream links, and mentioned users. An unavailable upstream event is recorded as `null`. |
| `has_text`, `embedding` | Whether the event contains an original expression, and its 32-dimensional numeric feature vector when present. |

The distributed files retain numeric features and use local identifiers and relative timestamps in place of source identifiers and timestamps. The accompanying license applies to the example data. [Data license](LICENSE.txt)
