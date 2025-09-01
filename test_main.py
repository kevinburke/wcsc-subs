#!/usr/bin/env python3
"""
Tests for the soccer substitution optimizer.
"""

import unittest
from unittest.mock import patch
from io import StringIO
import sys
from main import create_substitution_model, solve_and_print_schedule
from ortools.sat.python import cp_model


class TestSubstitutionOptimizer(unittest.TestCase):
    """Test cases for the substitution optimizer."""

    def setUp(self):
        """Set up test fixtures."""
        self.maxDiff = None

    def _capture_output(self, model, variables, time_limit=10):
        """Helper to capture printed output from solve_and_print_schedule."""
        output = StringIO()
        with patch("sys.stdout", output):
            success = solve_and_print_schedule(model, variables, time_limit)
        return success, output.getvalue()

    def test_single_period_constraint_enforcement(self):
        """
        Test that max_time_without_sub constraint is properly enforced in a single period.
        With max_time_without_sub = 3.5 minutes, no playing segment should exceed this.
        """
        # Create model with specific parameters
        model, variables = create_substitution_model(
            num_players=6,
            players_on_field=3,
            num_periods=1,
            minutes_per_period=7.0,
            min_gap_from_period_edge=1.5,  # 90 seconds
            max_consecutive_bench_time=10.0,  # Not relevant for this test
            max_subs_per_break=3,
            playing_time_tolerance=0.25,
            min_on_field_minutes=1.5,  # 90 seconds minimum on field
            max_time_without_sub_minutes=3.5,  # Max segment length
        )

        # Solve and capture output
        success, output = self._capture_output(model, variables)

        # Verify solution was found
        self.assertTrue(success, "Should find a solution")

        # Parse the output to check segment lengths
        lines = output.split("\n")
        segments = []
        for line in lines:
            if "Time " in line and "-" in line and "[" in line:
                # Extract time range like "Time 0:00-3:14: [P5, P6, P7]"
                full_time_part = line.split("Time ")[1].split(": [")[0]  # "0:00-3:14"
                start_time, end_time = full_time_part.split("-")

                # Convert to seconds for easier comparison
                def time_to_seconds(time_str):
                    parts = time_str.split(":")
                    return int(parts[0]) * 60 + int(parts[1])

                start_seconds = time_to_seconds(start_time)
                end_seconds = time_to_seconds(end_time)
                duration_minutes = (end_seconds - start_seconds) / 60.0
                segments.append(duration_minutes)

        # Verify no segment exceeds 3.5 minutes
        max_allowed_minutes = 3.5
        for i, duration in enumerate(segments):
            self.assertLessEqual(
                duration,
                max_allowed_minutes + 0.01,  # Small tolerance for rounding
                f"Segment {i+1} has duration {duration:.2f} minutes, exceeds limit of {max_allowed_minutes}",
            )

        # Test model constraints directly
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        self.assertIn(status, [cp_model.OPTIMAL, cp_model.FEASIBLE])

        # Verify playing time distribution is reasonably fair
        total_quarter_minutes = 7 * 4  # 7 minutes * 4 quarter-minutes per minute
        expected_playing_time = (
            3 * total_quarter_minutes
        ) / 6  # 3 players on field, 6 total

        for p in range(6):
            actual_playing_time = solver.Value(
                variables["player_total_quarter_minutes"][p]
            )
            # Allow more tolerance since we now have more constraints
            self.assertAlmostEqual(
                actual_playing_time,
                expected_playing_time,
                delta=2,
                msg=f"Player {p+1} should get approximately {expected_playing_time} quarter-minutes",
            )

    def test_model_parameters_stored_correctly(self):
        """Test that model parameters are stored correctly in variables dict."""
        min_on_field = 2.0
        max_no_sub = 4.0

        model, variables = create_substitution_model(
            num_players=7,
            players_on_field=3,
            num_periods=2,
            minutes_per_period=6.0,
            min_on_field_minutes=min_on_field,
            max_time_without_sub_minutes=max_no_sub,
        )

        self.assertEqual(variables["min_on_field_minutes"], min_on_field)
        self.assertEqual(variables["max_time_without_sub_minutes"], max_no_sub)
        self.assertEqual(variables["num_players"], 7)
        self.assertEqual(variables["players_on_field"], 3)
        self.assertEqual(variables["num_periods"], 2)
        self.assertEqual(variables["minutes_per_period"], 6.0)

    def test_no_solution_with_impossible_constraints(self):
        """Test that impossible constraints result in no solution."""
        # Create impossible scenario: 7-minute period, max 1 minute without sub,
        # but minimum 2-minute gap from period edges means no subs are possible
        model, variables = create_substitution_model(
            num_players=6,
            players_on_field=3,
            num_periods=1,
            minutes_per_period=7.0,
            min_gap_from_period_edge=3.0,  # 3 minutes from each edge = impossible
            max_time_without_sub_minutes=1.0,  # Forces frequent subs
            min_on_field_minutes=1.5,
        )

        success, output = self._capture_output(model, variables, time_limit=5)
        self.assertFalse(
            success, "Should not find solution with impossible constraints"
        )
        self.assertIn("No solution found", output)

    def test_multi_period_max_time_constraint_violation(self):
        """
        Test case that reproduces the issue where segments exceed max_time_without_sub.
        Based on user report: segments like 3:15-6:59 (3:45 duration) appear even with 3:30 threshold.
        """
        # Use parameters similar to the user's example
        model, variables = create_substitution_model(
            num_players=7,
            players_on_field=3,
            num_periods=3,
            minutes_per_period=7.0,
            min_gap_from_period_edge=1.5,
            max_consecutive_bench_time=10.0,
            max_subs_per_break=3,
            playing_time_tolerance=0.25,
            min_on_field_minutes=1.5,
            max_time_without_sub_minutes=3.5,  # Should prevent segments > 3:30
        )

        success, output = self._capture_output(model, variables, time_limit=30)
        self.assertTrue(success, "Should find a solution")

        # Parse the output to find all time segments
        lines = output.split("\n")
        segments = []
        current_period = None

        for line in lines:
            if line.strip().startswith("Period "):
                current_period = int(line.strip().split()[1].rstrip(":"))
            elif "Time " in line and "-" in line and "[" in line:
                # Extract time range like "Time 0:00-3:14: [P5, P6, P7]"
                time_part = line.split("Time ")[1].split(":")[0:2]  # Get the time range
                full_time_part = line.split("Time ")[1].split(": [")[0]  # "0:00-3:14"
                start_time, end_time = full_time_part.split("-")

                # Convert to seconds for easier comparison
                def time_to_seconds(time_str):
                    parts = time_str.split(":")
                    return int(parts[0]) * 60 + int(parts[1])

                start_seconds = time_to_seconds(start_time)
                end_seconds = time_to_seconds(end_time)
                duration_seconds = end_seconds - start_seconds
                duration_minutes = duration_seconds / 60.0

                segments.append(
                    {
                        "period": current_period,
                        "start": start_time,
                        "end": end_time,
                        "duration_minutes": duration_minutes,
                        "duration_seconds": duration_seconds,
                    }
                )

        # Check for segments that exceed the max_time_without_sub constraint
        max_allowed_minutes = 3.5
        violations = []
        for segment in segments:
            if segment["duration_minutes"] > max_allowed_minutes:
                violations.append(segment)

        # Print details for debugging
        if violations:
            print("\nViolations found:")
            for v in violations:
                print(
                    f"  Period {v['period']}: {v['start']}-{v['end']} = {v['duration_minutes']:.2f} minutes"
                )

        # This test should fail if there are violations, helping us identify the bug
        self.assertEqual(
            len(violations),
            0,
            f"Found {len(violations)} segments exceeding {max_allowed_minutes} minutes: {violations}",
        )


class TestQuarterMinuteConversion(unittest.TestCase):
    """Test quarter-minute time conversion functions."""

    def test_quarter_minutes_to_display(self):
        """Test conversion from quarter-minutes to MM:SS format."""
        from main import quarter_minutes_to_display

        # Test various times
        self.assertEqual(quarter_minutes_to_display(0), "0:00")  # 0 seconds
        self.assertEqual(quarter_minutes_to_display(1), "0:15")  # 15 seconds
        self.assertEqual(quarter_minutes_to_display(4), "1:00")  # 1 minute
        self.assertEqual(quarter_minutes_to_display(14), "3:30")  # 3:30
        self.assertEqual(quarter_minutes_to_display(28), "7:00")  # 7 minutes

    def test_quarter_minutes_to_end_display(self):
        """Test conversion for segment end times."""
        from main import quarter_minutes_to_end_display

        # End display adds 14 seconds to show the last second of that quarter-minute
        self.assertEqual(quarter_minutes_to_end_display(0), "0:14")  # 14 seconds
        self.assertEqual(quarter_minutes_to_end_display(1), "0:29")  # 29 seconds
        self.assertEqual(quarter_minutes_to_end_display(4), "1:14")  # 1:14
        self.assertEqual(quarter_minutes_to_end_display(14), "3:44")  # 3:44


if __name__ == "__main__":
    unittest.main()
