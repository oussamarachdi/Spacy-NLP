import json
from .label_mapping import LABEL_MAP

def resolve_overlaps(entities):
    entities = sorted(entities, key=lambda x: (x[0], -(x[1] - x[0])))
    clean = []
    for s, e, l in entities:
        if all(e <= cs or s >= ce for cs, ce, _ in clean):
            clean.append((s, e, l))
    return clean


def clean_entity_spans(text, entities):
    clean_entities = []
    for start, end, label in entities:
        span_text = text[start:end]
        # Strip leading/trailing whitespace and adjust start/end
        stripped_text = span_text.strip()
        if not stripped_text:
            continue
            
        new_start = start + span_text.find(stripped_text)
        new_end = new_start + len(stripped_text)
        
        clean_entities.append((new_start, new_end, label))
    return clean_entities

def load_data(path):
    data = []
    with open(path, encoding="utf-8") as f:
        content = f.read()

    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(content):
        while pos < len(content) and content[pos].isspace():
            pos += 1
        if pos >= len(content):
            break

        try:
            record, pos = decoder.raw_decode(content, pos)
        except json.JSONDecodeError:
            break

        text = record["content"]
        entities = []

        if record["annotation"]:
            for ann in record["annotation"]:
                if not ann.get("label"):
                    continue
                raw = ann["label"][0]
                label = LABEL_MAP.get(raw)
                if label is None:
                    continue

                for p in ann["points"]:
                    s, e = p["start"], p["end"]
                    if isinstance(s, int) and isinstance(e, int) and s < e:
                        entities.append((s, e, label))

        entities = clean_entity_spans(text, entities)
        entities = resolve_overlaps(entities)
        data.append((text, {"entities": entities}))
    return data
