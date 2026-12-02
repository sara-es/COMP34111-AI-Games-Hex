
import csv
import re
import statistics
import subprocess
import sys
import time


NUM_GAMES = 10
START_SEED = 1234
BOARD_SIZE = 11                 # coursework default
GAME_TIMEOUT = 600              # seconds before a game counts as a timeout
RESULTS_FILE = "results.csv"

OUR_NAME = "Group016Agent"
OPP_NAME = "NaiveAgent"

OUR_AGENT = "agents.Group016.Group016Agent Group016Agent"
OPP_AGENT = "agents.DefaultAgents.NaiveAgent NaiveAgent"

# Matches lines such as "  Red: 19.025 s" / "  Blue: 0.016 s"
MOVE_TIME_RE = re.compile(r"^\s*(Red|Blue):\s*(\d+(?:\.\d+)?)\s*s\b",
                          re.IGNORECASE | re.MULTILINE)

# this is to identify the winner


def parse_winner_colour(output):
    """Find the line starting with 'winner,' and return its 2nd value (Red/Blue)."""
    for line in output.splitlines():
        if line.strip().lower().startswith("winner,"):
            parts = line.strip().split(",")
            if len(parts) >= 2:
                return parts[1].strip().capitalize()
    return ""

# extracts both players' move times


def parse_move_times(output):
    """Return {'Red': seconds, 'Blue': seconds}, using the last match for each colour."""
    times = {}
    for colour, value in MOVE_TIME_RE.findall(output):
        times[colour.capitalize()] = float(value)
    return times

# runs one game


def run_game(red_agent, blue_agent, seed, our_colour):
    """Run exactly one game. our_colour is 'Red' or 'Blue' for Group016."""
    cmd = [
        sys.executable, "Hex.py",
        "-p1", red_agent,
        "-p2", blue_agent,
        "-b", str(BOARD_SIZE),
        "--seed", str(seed),
    ]

    result = {
        "seed": seed,
        "our_colour": our_colour,
        "winner_colour": "",
        "winner": "",
        "duration": 0.0,
        "our_move_time": None,
        "opp_move_time": None,
        "status": "ok",
    }

    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=GAME_TIMEOUT)
        result["duration"] = time.perf_counter() - start
        output = proc.stdout + "\n" + proc.stderr

        if proc.returncode != 0 or "Traceback" in output:
            result["status"] = "crash"

        # Winner: translate colour -> agent
        colour = parse_winner_colour(output)
        result["winner_colour"] = colour
        if colour:
            result["winner"] = OUR_NAME if colour == our_colour else OPP_NAME
        elif result["status"] == "ok":
            result["status"] = "no_result"

        # Move times: pick ours/theirs based on colour assignment
        times = parse_move_times(output)
        opp_colour = "Blue" if our_colour == "Red" else "Red"
        result["our_move_time"] = times.get(our_colour)
        result["opp_move_time"] = times.get(opp_colour)

    except subprocess.TimeoutExpired:
        result["duration"] = time.perf_counter() - start
        result["status"] = "timeout"

    return result

# runs multiple games.


def run_matches(num_games=NUM_GAMES, start_seed=START_SEED):
    """Alternate colours, give each game its own seed, collect results."""
    results = []
    for i in range(num_games):
        seed = start_seed + i
        if i % 2 == 0:   # games 1, 3, 5... -> Group016 is Red
            red, blue, our_colour = OUR_AGENT, OPP_AGENT, "Red"
            red_name, blue_name = OUR_NAME, OPP_NAME
        else:            # games 2, 4, 6... -> Group016 is Blue
            red, blue, our_colour = OPP_AGENT, OUR_AGENT, "Blue"
            red_name, blue_name = OPP_NAME, OUR_NAME

        print(f"Game {i + 1}/{num_games}: Red={red_name} Blue={blue_name} "
              f"seed={seed} ...", end=" ", flush=True)
        res = run_game(red, blue, seed, our_colour)
        res["game"] = i + 1
        res["red"], res["blue"] = red_name, blue_name
        results.append(res)
        print(f"{res['status']} | winner={res['winner'] or '-'} "
              f"| {res['duration']:.1f}s")
    return results

# generate report :


def _mean(values):
    return statistics.mean(values) if values else None


def _fmt(value, unit="s", digits=3):
    return f"{value:.{digits}f}{unit}" if value is not None else "n/a"


def generate_report(results, csv_path=RESULTS_FILE):
    """Print a summary and save per-game results to CSV."""
    completed = [r for r in results if r["status"] == "ok"]
    crashes = sum(r["status"] == "crash" for r in results)
    timeouts = sum(r["status"] == "timeout" for r in results)
    no_result = sum(r["status"] == "no_result" for r in results)

    ours = sum(r["winner"] == OUR_NAME for r in completed)
    theirs = sum(r["winner"] == OPP_NAME for r in completed)
    win_rate = (ours / len(completed) * 100) if completed else 0.0

    avg_duration = _mean([r["duration"] for r in completed])

    def our_times(colour=None):
        return [r["our_move_time"] for r in results
                if r["our_move_time"] is not None
                and (colour is None or r["our_colour"] == colour)]

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "red", "blue", "seed", "our_colour",
                         "winner_colour", "winner", "status", "duration_s",
                         "our_move_time_s", "opp_move_time_s"])
        for r in results:
            writer.writerow([
                r["game"], r["red"], r["blue"], r["seed"], r["our_colour"],
                r["winner_colour"], r["winner"], r["status"],
                f"{r['duration']:.2f}",
                "" if r["our_move_time"] is None else r["our_move_time"],
                "" if r["opp_move_time"] is None else r["opp_move_time"],
            ])

    print("\n" + "=" * 46)
    print("PERFORMANCE REPORT")
    print("=" * 46)
    print(f"Total games run:          {len(results)}")
    print(f"Games completed:          {len(completed)}")
    print(f"{OUR_NAME} wins:      {ours}")
    print(f"{OPP_NAME} wins:        {theirs}")
    print(f"{OUR_NAME} win rate:  {win_rate:.1f}%")
    print(f"Avg game duration:        {_fmt(avg_duration, digits=2)}")
    print("Group016 total move time per game (start-up excluded):")
    print(f"  as Red:                 {_fmt(_mean(our_times('Red')))}")
    print(f"  as Blue:                {_fmt(_mean(our_times('Blue')))}")
    print(f"  overall:                {_fmt(_mean(our_times()))}")
    print(
        f"Crashes: {crashes} | Timeouts: {timeouts} | Unparsed results: {no_result}")
    print(f"Per-game results saved to {csv_path}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else NUM_GAMES
    generate_report(run_matches(n))
