import argparse
import json
from statistics import mean, median
from time import perf_counter


CHAT = "I have an hour free after work and want to spend less time on my phone. What would you do with that hour?"
DIALOGUE = [
    {"role": "user", "content": CHAT},
    {"role": "assistant", "content": "I'd take a short walk and then cook something I enjoy."},
    {"role": "user", "content": "It's raining and I only have rice, eggs and onions. Walk me through an easy dinner."},
]
CASES = {
    "chat": [{"role": "user", "content": CHAT}],
    "followup": DIALOGUE,
    "long": [
        {
            "role": "user",
            "content": "Help me plan my weekend. Here are some ideas from my friends.\n"
            + "\n".join(
                f"{day} at {hour}:00 we could {activity}."
                for day in ("Saturday", "Sunday")
                for hour in (9, 11, 13, 16)
                for activity in ("take a walk by the river", "catch up over coffee", "try a new recipe")
            )
            + "\nI have a two-hour window each morning. Pick two different activities and explain your choices.",
        }
    ],
}


class TimedDevice:
    def __init__(self, device):
        self.device = device
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.device, name)

    def run(self):
        self.start = perf_counter()
        self.device.run()

    def sync(self):
        self.device.sync()
        self.seconds += perf_counter() - self.start


def run_once(server, model, messages, profile, temperature, tokens, validate=False):
    import torch

    model.profile = profile
    config = server._build_gen_config(
        {"temperature": temperature, "max_tokens": tokens, "seed": 42, "enable_thinking": False}
    )
    device = model.decode_profiles[profile].model
    device.seconds = 0
    start = perf_counter()
    prompt = server._prepare_chat_inputs(model, messages, tools=None, enable_thinking=False)
    first = None
    last = None
    for item in server._generate_stream(model, *prompt, config, [], thinking_budget=0):
        if item.get("piece") and first is None:
            first = perf_counter() - start
        if item.get("done"):
            last = item
    wall = perf_counter() - start
    if first is None or last is None or last["completion_tokens"] < 2:
        raise RuntimeError("Too few visible tokens for a comparison")
    stats = last["metrics"]
    if stats["profile"] != profile or stats["steps"] < 1:
        raise RuntimeError("Benchmark ran a different graph than requested")
    if validate:
        if profile != "decisions":
            session = model.decode
            if stats.get("alternate") and stats["steps"] % 2 == 0:
                session = model.twins[session]
            values = session.output("logits")
            if not torch.isfinite(values).all() or (values.abs() >= 65504).any():
                raise ValueError(f"Invalid or saturated final scores in {profile}")
    return dict(
        stats,
        first_text_s=first,
        wall_s=wall,
        run_sync_s=stats["run_sync_and_state_s"] if stats.get("alternate") else device.seconds,
        completion_tokens=last["completion_tokens"],
        prompt_tokens=last["prompt_tokens"],
        finish_reason=last["finish_reason"],
    )


def summary(rows):
    groups = {}
    for key in ("tokens_per_second", "first_text_s", "wall_s", "run_sync_s", "decode_s"):
        values = [row[key] for row in rows]
        mid = median(values)
        groups[key] = dict(
            median=mid,
            mean=mean(values),
            min=min(values),
            max=max(values),
            spread_pct=100 * (max(values) - min(values)) / max(mid, 1e-9),
        )
    groups["median_ms_per_step"] = {
        key: median(1000 * row[key] / row["steps"] for row in rows)
        for key in (
            "inputs_s",
            "upload_and_setup_s",
            "run_sync_s",
            "run_sync_and_state_s",
            "download_s",
            "ple_swap_s",
            "other_s",
        )
    }
    groups["matches_reference"] = all(row["matches_reference"] for row in rows)
    groups["noisy"] = groups["tokens_per_second"]["spread_pct"] > 5
    return groups


def measure(server, model, case, temperature, tokens, repeats):
    profiles = ["reference", "host", "logits"]
    if temperature == 0 and "decisions" in model.decode_profiles:
        profiles.append("decisions")
    data = {key: [] for key in profiles}
    target = None
    for n in range(repeats + 1):
        offset = n % len(profiles)
        for profile in profiles[offset:] + profiles[:offset]:
            row = run_once(server, model, CASES[case], profile, temperature, tokens, validate=n == 0)
            if target is None:
                target = row["token_digest"]
            row["matches_reference"] = row["token_digest"] == target
            row["trial"] = n
            data[profile].append(row)
            print(json.dumps(dict(case=case, temperature=temperature, **row)), flush=True)
    for profile in profiles:
        result = summary(data[profile][1:])
        result["matches_reference"] &= data[profile][0]["matches_reference"]
        print(json.dumps(dict(case=case, temperature=temperature, profile=profile, summary=result)), flush=True)


def main():
    import server
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=["chat", "followup"])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--temperature", nargs="+", type=float, default=[0.7, 0.0])
    args = parser.parse_args()
    if args.repeats < 5 or args.tokens < 2:
        parser.error("Need five measured repetitions and at least two output tokens")
    server.state.load()
    if not server.state.ready:
        raise RuntimeError(server.state.error)
    model = server.state.model
    try:
        for session in set(model.decode_profiles.values()):
            session.model = TimedDevice(session.model)
        with torch.inference_mode():
            for name in args.case:
                for temperature in args.temperature:
                    measure(server, model, name, temperature, args.tokens, args.repeats)
    finally:
        server.state.close()


if __name__ == "__main__":
    main()
