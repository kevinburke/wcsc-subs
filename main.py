#!/usr/bin/env python3
"""
Soccer Substitution Optimizer using Google OR-Tools CP-SAT Solver

This script finds an optimal substitution schedule that:
- Gives each player roughly equal playing time
- Minimizes the number of substitution breaks
- Avoids substitutions near the start/end of periods
- Ensures no player sits out for too long continuously
"""

from ortools.sat.python import cp_model
import numpy as np
from typing import List, Tuple, Dict
import argparse


def create_substitution_model(
    num_players: int = 7,
    players_on_field: int = 3,
    num_periods: int = 3,
    minutes_per_period: float = 7.0,
    min_gap_from_period_edge: float = 1.5,  # 90 seconds = 1.5 minutes
    max_consecutive_bench_time: float = 10.0,  # Maximum minutes on bench in a row
    max_subs_per_break: int = 3,  # Maximum substitutions at one break
    playing_time_tolerance: float = 0.25,  # +/- minutes from target playing time
    min_on_field_minutes: float = 1.5,  # minimum stint on field
    max_time_without_sub_minutes: float = 3.5,  # max gap between sub breaks
) -> Tuple[cp_model.CpModel, Dict]:
    """
    Create OR-Tools CP-SAT model for soccer substitution optimization.
    """
    model = cp_model.CpModel()

    # Convert minutes to quarter-minute intervals (15-second increments)
    # All time calculations will be in quarter-minute units internally
    quarter_minutes_per_period = int(minutes_per_period * 4)
    total_quarter_minutes = num_periods * quarter_minutes_per_period
    min_gap_quarter_minutes = int(min_gap_from_period_edge * 4)
    min_on_field_qm = int(min_on_field_minutes * 4)
    max_no_sub_qm = int(max_time_without_sub_minutes * 4)
    max_bench_quarter_minutes = int(max_consecutive_bench_time * 4)
    tolerance_quarter_minutes = int(playing_time_tolerance * 4)

    # Time points where substitutions can happen (excluding near period boundaries)
    allowed_sub_times_set = set()
    for period in range(num_periods):
        period_start = period * quarter_minutes_per_period
        period_end = (period + 1) * quarter_minutes_per_period

        # Allow a substitution exactly at the period break (start of periods 2..N)
        if period > 0:
            allowed_sub_times_set.add(period_start)

        # Add time points within the period, avoiding edges
        for quarter_minute in range(period_start, period_end):
            # Check if far enough from period boundaries
            if (
                quarter_minute - period_start >= min_gap_quarter_minutes
                and period_end - quarter_minute > min_gap_quarter_minutes
            ):
                allowed_sub_times_set.add(quarter_minute)

    allowed_sub_times = sorted(allowed_sub_times_set)

    # Separate period breaks from in-period substitution times for objective function
    period_breaks = set()
    in_period_sub_times = set()

    for period in range(num_periods):
        period_start = period * quarter_minutes_per_period
        if period > 0 and period_start in allowed_sub_times_set:
            period_breaks.add(period_start)

    in_period_sub_times = allowed_sub_times_set - period_breaks

    # Decision variables

    # player_playing[p][t] = 1 if player p is playing at quarter-minute t
    player_playing = {}
    for p in range(num_players):
        for t in range(total_quarter_minutes):
            player_playing[p, t] = model.NewBoolVar(f"player_{p}_quarter_minute_{t}")

    # sub_happens[t] = 1 if substitution happens at quarter-minute t
    sub_happens = {}
    for t in allowed_sub_times:
        sub_happens[t] = model.NewBoolVar(f"sub_at_{t}")

    # bench_before[p,t] = 1 if p was on bench just before break t (i.e., at t-1)
    bench_before = {}
    for p in range(num_players):
        for t in allowed_sub_times:
            bench_before[p, t] = model.NewBoolVar(f"bench_before_p{p}_t{t}")

    # player_subbed_in[p][t] = 1 if player p is subbed in at time t
    player_subbed_in = {}
    # player_subbed_out[p][t] = 1 if player p is subbed out at time t
    player_subbed_out = {}
    for p in range(num_players):
        for t in allowed_sub_times:
            player_subbed_in[p, t] = model.NewBoolVar(f"player_{p}_in_at_{t}")
            player_subbed_out[p, t] = model.NewBoolVar(f"player_{p}_out_at_{t}")

    # left_out[p,t] = 1 if p was bench before t, and a break happens at t, and p is not subbed in at t
    left_out = {}
    for p in range(num_players):
        for t in allowed_sub_times:
            left_out[p, t] = model.NewBoolVar(f"left_out_p{p}_t{t}")

    # Constraints

    # 1. Exactly players_on_field players must be playing at each quarter-minute
    for t in range(total_quarter_minutes):
        model.Add(
            sum(player_playing[p, t] for p in range(num_players)) == players_on_field
        )

    # 1b. Define bench_before at breaks: bench_before + playing_at_(t-1) = 1
    for p in range(num_players):
        for t in allowed_sub_times:
            # t >= 1 always holds here because period starts are >= quarter_minutes_per_period
            model.Add(bench_before[p, t] + player_playing[p, t - 1] == 1)

    # 2. Link substitutions to playing status changes
    for p in range(num_players):
        for t in allowed_sub_times:
            if t > 0:
                # Player subbed in: not playing at t-1, playing at t
                model.Add(
                    player_playing[p, t] - player_playing[p, t - 1]
                    <= player_subbed_in[p, t]
                )
                model.Add(
                    player_playing[p, t] - player_playing[p, t - 1]
                    >= -player_subbed_out[p, t]
                )

                # If subbed in, must be playing after and not before
                model.AddImplication(player_subbed_in[p, t], player_playing[p, t])
                model.AddImplication(
                    player_subbed_in[p, t], player_playing[p, t - 1].Not()
                )

                # If subbed out, must not be playing after and was playing before
                model.AddImplication(
                    player_subbed_out[p, t], player_playing[p, t].Not()
                )
                model.AddImplication(player_subbed_out[p, t], player_playing[p, t - 1])

    # 3. If any player is subbed, then a substitution happens
    for t in allowed_sub_times:
        # If any player subbed in or out, sub must happen
        for p in range(num_players):
            model.AddImplication(player_subbed_in[p, t], sub_happens[t])
            model.AddImplication(player_subbed_out[p, t], sub_happens[t])

        # Limit number of substitutions per break
        model.Add(
            sum(player_subbed_in[p, t] for p in range(num_players))
            <= max_subs_per_break
        )
        model.Add(
            sum(player_subbed_out[p, t] for p in range(num_players))
            <= max_subs_per_break
        )

        # Number in must equal number out
        model.Add(
            sum(player_subbed_in[p, t] for p in range(num_players))
            == sum(player_subbed_out[p, t] for p in range(num_players))
        )

        # If a "sub break" is flagged, at least one actual player change must happen
        model.Add(
            sum(player_subbed_in[p, t] for p in range(num_players)) >= sub_happens[t]
        )

        # Prevent phantom breaks
        model.Add(
            sum(player_subbed_in[p, t] for p in range(num_players)) >= sub_happens[t]
        )

    # 3b. Define "left_out" at active breaks: left_out ↔ (bench_before ∧ sub_happens ∧ ¬sub_in)
    for p in range(num_players):
        for t in allowed_sub_times:
            model.AddImplication(left_out[p, t], bench_before[p, t])
            model.AddImplication(left_out[p, t], sub_happens[t])
            model.AddImplication(left_out[p, t], player_subbed_in[p, t].Not())
            model.Add(left_out[p, t] == 1).OnlyEnforceIf(
                [bench_before[p, t], sub_happens[t], player_subbed_in[p, t].Not()]
            )

    # 4. Continuity constraint - if no sub happens, lineup stays the same
    for t in range(1, total_quarter_minutes):
        if t in allowed_sub_times:
            for p in range(num_players):
                # If no sub happens and player wasn't subbed, status continues
                no_personal_sub = model.NewBoolVar(f"no_personal_sub_{p}_{t}")
                model.Add(
                    player_subbed_in[p, t] + player_subbed_out[p, t] == 0
                ).OnlyEnforceIf(no_personal_sub)
                model.Add(
                    player_subbed_in[p, t] + player_subbed_out[p, t] >= 1
                ).OnlyEnforceIf(no_personal_sub.Not())

                # If no personal sub, playing status continues
                model.Add(
                    player_playing[p, t] == player_playing[p, t - 1]
                ).OnlyEnforceIf(no_personal_sub)
        else:
            # No subs allowed at this time, so lineup must stay the same
            for p in range(num_players):
                model.Add(player_playing[p, t] == player_playing[p, t - 1])

    # 4b. Minimum on-field stint length
    # (i) "sub-in -> cannot sub-out within min_on_field"
    if min_on_field_qm > 0:
        for p in range(num_players):
            for t in allowed_sub_times:
                # For any sub-in within the last min_on_field_qm before t, forbid sub-out at t
                # i.e., not (out@t and in@s) for any s with 0 < t-s < min_on_field_qm
                for s in allowed_sub_times:
                    if s < t and (t - s) < min_on_field_qm:
                        model.AddBoolOr(
                            [
                                player_subbed_out[p, t].Not(),
                                player_subbed_in[p, s].Not(),
                            ]
                        )

        # (ii) "period start -> first affecting sub" must respect min_on_field for starters
        # If a player is on the field at the start of a period, they cannot be subbed out
        # during the first min_on_field_qm of that period unless they were subbed IN earlier in that period
        # (which is impossible before the first allowed sub time, but we code it generally).
        for period in range(num_periods):
            S = period * quarter_minutes_per_period
            period_end = (period + 1) * quarter_minutes_per_period
            early_t = [
                t
                for t in allowed_sub_times
                if S < t < min(S + min_on_field_qm, period_end)
            ]
            for t in early_t:
                prev_in_times = [s for s in allowed_sub_times if S < s < t]
                # Include the period break itself (s == S) in case a player was subbed IN at the period start.
                prev_in_times = [s for s in allowed_sub_times if S <= s < t]
                for p in range(num_players):
                    if prev_in_times:
                        # If out at t, there must have been an in for this player earlier in this period
                        model.AddBoolOr(
                            [player_subbed_out[p, t].Not()]
                            + [player_subbed_in[p, s] for s in prev_in_times]
                        )
                    else:
                        # No allowed earlier sub-in in this period; then nobody can be subbed OUT at t
                        # if they were a starter for this period. Enforce by forbidding sub-out at t outright.
                        model.Add(player_subbed_out[p, t] == 0)

    # 4c. Maximum time without a substitution break (team-level)
    # Enforce: No uninterrupted playing segment should exceed max_time_without_sub minutes
    # We do this by ensuring that in every time window of max_no_sub_qm length,
    # there must be at least one substitution OR the window must span a period boundary
    if max_no_sub_qm > 0:
        for period in range(num_periods):
            S = period * quarter_minutes_per_period
            period_end = (period + 1) * quarter_minutes_per_period

            # For every possible starting point in the period, check windows of max_no_sub_qm length
            for window_start in range(S, period_end):
                window_end = min(window_start + max_no_sub_qm, period_end)

                # If this window spans the full max_no_sub_qm duration within the period
                if window_end - window_start == max_no_sub_qm:
                    # Find substitutions that could break this window
                    breaking_subs = [
                        t for t in allowed_sub_times if window_start < t < window_end
                    ]

                    if breaking_subs:
                        # At least one substitution must happen within this window
                        model.Add(sum(sub_happens[t] for t in breaking_subs) >= 1)

    # 4d. BENCH FAIRNESS across consecutive active breaks:
    # If a player was "left_out" at the last active break, they MUST be subbed in at the next active break.
    if len(allowed_sub_times) >= 2:
        # Build a running state over the ordered candidate breaks.
        break_points = allowed_sub_times  # alias for clarity
        last_left_out = {}
        for p in range(num_players):
            for i, bp in enumerate(break_points):
                last_left_out[p, i] = model.NewBoolVar(f"last_left_out_p{p}_i{i}")
                if i == 0:
                    # If first break is active, state = left_out at this break; else 0 (no previous active break)
                    model.Add(last_left_out[p, i] == left_out[p, bp]).OnlyEnforceIf(
                        sub_happens[bp]
                    )
                    model.Add(last_left_out[p, i] == 0).OnlyEnforceIf(
                        sub_happens[bp].Not()
                    )
                else:
                    # If this break isn't active, carry state forward
                    model.Add(
                        last_left_out[p, i] == last_left_out[p, i - 1]
                    ).OnlyEnforceIf(sub_happens[bp].Not())
                    # If it is active, refresh from left_out at this break
                    model.Add(last_left_out[p, i] == left_out[p, bp]).OnlyEnforceIf(
                        sub_happens[bp]
                    )

        # Enforce "must come in next time" for each consecutive candidate break
        for p in range(num_players):
            for i, bp in enumerate(break_points):
                if i == 0:
                    continue
                # If this break is ACTIVE and previous ACTIVE break left p out,
                # then p must be subbed in now.
                model.Add(player_subbed_in[p, bp] == 1).OnlyEnforceIf(
                    [sub_happens[bp], last_left_out[p, i - 1]]
                )

    # 5. Maximum consecutive bench time constraint
    for p in range(num_players):
        for t in range(total_quarter_minutes - max_bench_quarter_minutes):
            # At least one quarter-minute of playing in each window
            model.Add(
                sum(
                    player_playing[p, t + i]
                    for i in range(max_bench_quarter_minutes + 1)
                )
                >= 1
            )

    # 6. Calculate total playing time for each player (in quarter-minutes)
    player_total_quarter_minutes = {}
    for p in range(num_players):
        player_total_quarter_minutes[p] = sum(
            player_playing[p, t] for t in range(total_quarter_minutes)
        )

    # 7. Fair playing time - minimize variance
    target_quarter_minutes = (players_on_field * total_quarter_minutes) // num_players
    min_quarter_minutes = target_quarter_minutes - tolerance_quarter_minutes
    max_quarter_minutes = target_quarter_minutes + tolerance_quarter_minutes

    for p in range(num_players):
        model.Add(player_total_quarter_minutes[p] >= min_quarter_minutes)
        model.Add(player_total_quarter_minutes[p] <= max_quarter_minutes)

    # Objective: Minimize number of in-period substitution breaks (period breaks are "free")
    model.Minimize(sum(sub_happens[t] for t in in_period_sub_times))

    # Store variables for solution extraction
    variables = {
        "player_playing": player_playing,
        "sub_happens": sub_happens,
        "player_subbed_in": player_subbed_in,
        "player_subbed_out": player_subbed_out,
        "player_total_quarter_minutes": player_total_quarter_minutes,
        "allowed_sub_times": allowed_sub_times,
        "num_players": num_players,
        "total_quarter_minutes": total_quarter_minutes,
        "quarter_minutes_per_period": quarter_minutes_per_period,
        "num_periods": num_periods,
        "players_on_field": players_on_field,
        "minutes_per_period": minutes_per_period,  # Keep original for display
        "min_on_field_minutes": min_on_field_minutes,
        "max_time_without_sub_minutes": max_time_without_sub_minutes,
        "period_breaks": period_breaks,
        "in_period_sub_times": in_period_sub_times,
    }

    return model, variables


def quarter_minutes_to_display(quarter_minutes: int) -> str:
    """Convert quarter-minutes to MM:SS display format."""
    total_seconds = quarter_minutes * 15
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes}:{seconds:02d}"


def quarter_minutes_to_end_display(quarter_minutes: int) -> str:
    """Convert quarter-minutes to MM:SS display format for segment end times."""
    # For end times, we want to show the last second of that quarter-minute
    total_seconds = (
        quarter_minutes * 15 + 14
    )  # Add 14 seconds to get to end of quarter-minute
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes}:{seconds:02d}"


def solve_and_print_schedule(
    model: cp_model.CpModel, variables: Dict, time_limit_seconds: int = 10
) -> bool:
    """
    Solve the model and print the substitution schedule.
    """
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        print(f"No solution found! Status: {solver.StatusName(status)}")
        return False

    # Extract solution
    num_players = variables["num_players"]
    total_quarter_minutes = variables["total_quarter_minutes"]
    quarter_minutes_per_period = variables["quarter_minutes_per_period"]
    num_periods = variables["num_periods"]
    players_on_field = variables["players_on_field"]
    minutes_per_period = variables["minutes_per_period"]

    print("\n" + "=" * 60)
    print("SOCCER SUBSTITUTION SCHEDULE")
    print("=" * 60)

    # Print parameters
    total_minutes = total_quarter_minutes / 4
    print(f"\nParameters:")
    print(f"  • {num_players} players total, {players_on_field} on field")
    print(
        f"  • {num_periods} periods × {minutes_per_period} minutes = {total_minutes} minutes total"
    )
    print(
        f"  • Target: ~{(players_on_field * total_minutes) / num_players:.2f} minutes per player"
    )
    print(f"  • Min on-field stint: {variables['min_on_field_minutes']:.2f} min")
    print(f"  • Max gap w/o sub: {variables['max_time_without_sub_minutes']:.2f} min")

    # Find and print substitution events
    print(f"\n📋 SUBSTITUTION BREAKS:")
    print("-" * 40)

    bench_before = variables.get("bench_before", {})
    left_out = variables.get("left_out", {})
    period_breaks = variables.get("period_breaks", set())
    in_period_sub_times = variables.get("in_period_sub_times", set())

    sub_count = 0
    period_break_count = 0
    in_period_break_count = 0

    for t in variables["allowed_sub_times"]:
        if solver.Value(variables["sub_happens"][t]):
            sub_count += 1
            if t in period_breaks:
                period_break_count += 1
            else:
                in_period_break_count += 1
            period = (t // quarter_minutes_per_period) + 1
            quarter_minute_in_period = t % quarter_minutes_per_period
            time_display = quarter_minutes_to_display(quarter_minute_in_period)
            game_time_display = quarter_minutes_to_display(t)

            print(
                f"\n🔄 Break #{sub_count} - Period {period}, Time {time_display} (Game time {game_time_display}):"
            )

            # Find who's subbed
            subs_out = []
            subs_in = []
            for p in range(num_players):
                if solver.Value(variables["player_subbed_out"][p, t]):
                    subs_out.append(p + 1)
                if solver.Value(variables["player_subbed_in"][p, t]):
                    subs_in.append(p + 1)

            for i in range(len(subs_out)):
                print(f"   OUT: Player {subs_out[i]} → IN: Player {subs_in[i]}")

    if sub_count == 0:
        print("No substitutions during play - only at period breaks")

    # Print timeline
    print(f"\n👥 WHO'S PLAYING WHEN:")
    print("-" * 40)

    for period in range(num_periods):
        print(f"\nPeriod {period + 1}:")
        period_start = period * quarter_minutes_per_period
        period_end = (period + 1) * quarter_minutes_per_period

        # Find segments within this period
        current_players = None
        segment_start = period_start

        for t in range(period_start, period_end + 1):
            if t == period_end or t > period_start:
                players_at_t = []
                if t < total_quarter_minutes:
                    for p in range(num_players):
                        if solver.Value(variables["player_playing"][p, t]):
                            players_at_t.append(p + 1)

                if current_players is None:
                    current_players = players_at_t
                elif t == period_end or players_at_t != current_players:
                    # Print segment
                    quarter_minute_start = segment_start % quarter_minutes_per_period
                    if t == period_end:
                        # For end of period, show the full period duration
                        quarter_minute_end = quarter_minutes_per_period - 1
                    else:
                        # For substitution points, end just before the sub
                        quarter_minute_end = (t - 1) % quarter_minutes_per_period

                    time_start = quarter_minutes_to_display(quarter_minute_start)
                    time_end = quarter_minutes_to_end_display(quarter_minute_end)
                    players_str = ", ".join([f"P{p}" for p in sorted(current_players)])
                    print(f"  Time {time_start}-{time_end}: [{players_str}]")

                    if t < period_end:
                        current_players = players_at_t
                        segment_start = t

    # Print player statistics
    print(f"\n📊 PLAYER STATISTICS:")
    print("-" * 40)

    total_target = (players_on_field * total_minutes) / num_players

    print(f"\n{'Player':<10} {'Minutes':<10} {'Difference':<12} {'Percentage':<10}")
    print("-" * 42)

    for p in range(num_players):
        total_quarter_mins = solver.Value(variables["player_total_quarter_minutes"][p])
        total_mins = total_quarter_mins / 4  # Convert to minutes
        diff = total_mins - total_target
        percentage = (total_mins / total_target) * 100

        diff_str = f"+{diff:.2f}" if diff >= 0 else f"{diff:.2f}"
        print(f"Player {p+1:<3} {total_mins:<10.2f} {diff_str:<12} {percentage:.1f}%")

    # Calculate and print summary statistics
    playing_times = [
        solver.Value(variables["player_total_quarter_minutes"][p]) / 4
        for p in range(num_players)
    ]
    variance = np.var(playing_times)
    std_dev = np.std(playing_times)

    print(f"\n📈 SUMMARY:")
    print("-" * 40)
    print(f"  • In-period breaks (minimized): {in_period_break_count}")
    if period_break_count > 0:
        print(f"  • Period break subs (free): {period_break_count}")
    print(f"  • Total substitution breaks: {sub_count}")
    print(
        f"  • Playing time range: {min(playing_times):.2f}-{max(playing_times):.2f} minutes"
    )
    print(f"  • Standard deviation: {std_dev:.2f} minutes")
    print(f"  • Variance: {variance:.2f}")

    if status == cp_model.OPTIMAL:
        print(f"\n✅ Solution is OPTIMAL")
    else:
        print(f"\n⚠️ Solution is FEASIBLE but may not be optimal")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Optimize soccer substitution schedule"
    )
    parser.add_argument(
        "--players", type=int, default=7, help="Total number of players"
    )
    parser.add_argument(
        "--on-field", type=int, default=3, help="Players on field at once"
    )
    parser.add_argument("--periods", type=int, default=3, help="Number of periods")
    parser.add_argument(
        "--minutes-per-period", type=float, default=7.0, help="Minutes per period"
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=1.5,
        help="Minimum minutes from period start/end for subs",
    )
    parser.add_argument(
        "--max-bench",
        type=float,
        default=10.0,
        help="Maximum consecutive minutes on bench",
    )
    parser.add_argument(
        "--max-subs", type=int, default=3, help="Maximum substitutions per break"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.25,
        help="Playing time tolerance (+/- minutes from target, supports quarter-minute intervals like 0.25, 0.5, 0.75)",
    )
    parser.add_argument(
        "--time-limit", type=int, default=10, help="Solver time limit in seconds"
    )
    parser.add_argument(
        "--min-on-field",
        type=float,
        default=1.5,
        help="Minimum minutes a player must stay on the field after starting a period or being subbed in",
    )
    parser.add_argument(
        "--max-no-sub",
        type=float,
        default=3.5,
        help="Maximum minutes without any substitution break (per period). "
        "To allow exactly one break in a 7-min period, use 3.5.",
    )

    args = parser.parse_args()

    print("Creating optimization model...")
    model, variables = create_substitution_model(
        num_players=args.players,
        players_on_field=args.on_field,
        num_periods=args.periods,
        minutes_per_period=args.minutes_per_period,
        min_gap_from_period_edge=args.min_gap,
        max_consecutive_bench_time=args.max_bench,
        max_subs_per_break=args.max_subs,
        playing_time_tolerance=args.tolerance,
        min_on_field_minutes=args.min_on_field,
        max_time_without_sub_minutes=args.max_no_sub,
    )

    print(f"Solving (time limit: {args.time_limit} seconds)...")
    success = solve_and_print_schedule(model, variables, args.time_limit)

    if not success:
        print("\nTry adjusting constraints (e.g., --max-bench or --min-gap)")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
