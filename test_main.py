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
        with patch('sys.stdout', output):
            success = solve_and_print_schedule(model, variables, time_limit)
        return success, output.getvalue()
    
    def test_single_period_forced_sub_at_3_30(self):
        """
        Test the simplest case: single 7-minute period, 6 players, 3 on field.
        With max_time_without_sub = 3.5 minutes, should force exactly one sub at 3:30.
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
            max_time_without_sub_minutes=3.5  # Forces sub at 3:30
        )
        
        # Solve and capture output
        success, output = self._capture_output(model, variables)
        
        # Verify solution was found
        self.assertTrue(success, "Should find a solution")
        
        # Check that output mentions substitution at 3:30
        self.assertIn("3:30", output, "Should have substitution at 3:30")
        self.assertIn("Break #1", output, "Should have exactly one substitution break")
        self.assertNotIn("Break #2", output, "Should not have a second substitution break")
        
        # Test model constraints directly
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        self.assertIn(status, [cp_model.OPTIMAL, cp_model.FEASIBLE])
        
        # Verify exactly one substitution happens
        sub_count = sum(1 for t in variables['allowed_sub_times'] 
                       if solver.Value(variables['sub_happens'][t]))
        self.assertEqual(sub_count, 1, "Should have exactly one substitution break")
        
        # Find the substitution time and verify it's at 3:30 (14 quarter-minutes)
        sub_time = None
        for t in variables['allowed_sub_times']:
            if solver.Value(variables['sub_happens'][t]):
                sub_time = t
                break
        
        self.assertIsNotNone(sub_time, "Should find a substitution time")
        # 3:30 = 3.5 minutes = 14 quarter-minutes
        self.assertEqual(sub_time, 14, f"Substitution should be at quarter-minute 14 (3:30), but was at {sub_time}")
        
        # Verify playing time distribution is fair
        total_quarter_minutes = 7 * 4  # 7 minutes * 4 quarter-minutes per minute
        expected_playing_time = (3 * total_quarter_minutes) / 6  # 3 players on field, 6 total
        
        for p in range(6):
            actual_playing_time = solver.Value(variables['player_total_quarter_minutes'][p])
            # Allow some tolerance (within 1 quarter-minute = 15 seconds)
            self.assertAlmostEqual(
                actual_playing_time, expected_playing_time, delta=1,
                msg=f"Player {p+1} should get approximately {expected_playing_time} quarter-minutes"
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
            max_time_without_sub_minutes=max_no_sub
        )
        
        self.assertEqual(variables['min_on_field_minutes'], min_on_field)
        self.assertEqual(variables['max_time_without_sub_minutes'], max_no_sub)
        self.assertEqual(variables['num_players'], 7)
        self.assertEqual(variables['players_on_field'], 3)
        self.assertEqual(variables['num_periods'], 2)
        self.assertEqual(variables['minutes_per_period'], 6.0)
    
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
            min_on_field_minutes=1.5
        )
        
        success, output = self._capture_output(model, variables, time_limit=5)
        self.assertFalse(success, "Should not find solution with impossible constraints")
        self.assertIn("No solution found", output)


class TestQuarterMinuteConversion(unittest.TestCase):
    """Test quarter-minute time conversion functions."""
    
    def test_quarter_minutes_to_display(self):
        """Test conversion from quarter-minutes to MM:SS format."""
        from main import quarter_minutes_to_display
        
        # Test various times
        self.assertEqual(quarter_minutes_to_display(0), "0:00")   # 0 seconds
        self.assertEqual(quarter_minutes_to_display(1), "0:15")   # 15 seconds
        self.assertEqual(quarter_minutes_to_display(4), "1:00")   # 1 minute
        self.assertEqual(quarter_minutes_to_display(14), "3:30")  # 3:30
        self.assertEqual(quarter_minutes_to_display(28), "7:00")  # 7 minutes
        
    def test_quarter_minutes_to_end_display(self):
        """Test conversion for segment end times."""
        from main import quarter_minutes_to_end_display
        
        # End display adds 14 seconds to show the last second of that quarter-minute
        self.assertEqual(quarter_minutes_to_end_display(0), "0:14")   # 14 seconds
        self.assertEqual(quarter_minutes_to_end_display(1), "0:29")   # 29 seconds  
        self.assertEqual(quarter_minutes_to_end_display(4), "1:14")   # 1:14
        self.assertEqual(quarter_minutes_to_end_display(14), "3:44")  # 3:44


if __name__ == '__main__':
    unittest.main()