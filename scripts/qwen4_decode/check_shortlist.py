import json
import os
from unittest.mock import patch

import benchmark
import server
import torch


QUESTIONS = [
    (
        "move",
        "I'm moving to a new city next month and I won't know anyone. "
        "What's a realistic way to make friends if I'm a little shy?",
    ),
    (
        "lunch",
        "I made too much pasta last night. What would you do with the leftovers for lunch if you had ten minutes?",
    ),
    (
        "music",
        "I'm trying to get into jazz. What should I listen for when I hear a solo? "
        "Explain it like we're chatting over coffee.",
    ),
    (
        "birthday",
        "Help me plan a low-key birthday for a friend who loves books and hates being the center of attention.",
    ),
    (
        "morning",
        "Every morning I'm late because I can't find things. "
        "Suggest a routine I can try tomorrow without buying anything.",
    ),
    (
        "weather",
        "My little brother asked why rain smells so good after a dry spell. "
        "How would you explain that in simple English?",
    ),
    ("packing", "What's worth packing for a two-day train trip? Tell me what you'd leave at home too."),
    ("paint", "I want to start painting, but I don't know what to paint. Can you give me an easy first project?"),
    (
        "coffee",
        "For a friend who likes milky coffee, how would you explain the difference between a latte and a cappuccino?",
    ),
    ("walk", "What can I do to make my usual walk around the block more interesting?"),
]


def main():
    cores = os.sched_getaffinity(0) & {0, 9, 10, 11}
    if cores:
        os.sched_setaffinity(0, cores)
    torch.set_num_threads(2)
    server.state.load()
    if not server.state.ready:
        raise RuntimeError(server.state.error)
    model = server.state.model
    original = server._build_gen_config
    ok = True
    try:
        for session in set(model.decode_profiles.values()):
            session.model = benchmark.TimedDevice(session.model)
        for i, (name, question) in enumerate(QUESTIONS):
            options = {"seed": 927 + i}
            if i == 8:
                options["top_k"] = 40
            if i == 9:
                options["repetition_penalty"] = 1.1

            def build(body, opts=options):
                return original({**body, **opts})

            order = ["reference", "logits"] if i % 2 else ["logits", "reference"]
            t = 0.0 if i in (6, 7) else 0.7
            rows = []
            for role in order:
                with patch.object(server, "_build_gen_config", build):
                    row = benchmark.run_once(
                        server, model, [{"role": "user", "content": question}], role, t, 160, validate=True
                    )
                rows.append(row)
            match = (
                rows[0]["token_digest"] == rows[1]["token_digest"]
                and rows[0]["finish_reason"] == rows[1]["finish_reason"]
            )
            ok &= match
            for row in rows:
                print(
                    json.dumps(dict(case=name, trial=i, temperature=t, matches_reference=match, **options, **row)),
                    flush=True,
                )
    finally:
        server.state.close()
    if not ok:
        raise RuntimeError("Output mismatch")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
