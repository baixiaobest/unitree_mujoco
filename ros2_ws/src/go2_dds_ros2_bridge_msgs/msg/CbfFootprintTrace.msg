# Optional data for one footprint-mode solve, matched by stamp and sequence.
builtin_interfaces/Time stamp
uint64 sequence
# Barrier coefficients and acceleration use the body frame.
string formulation
float64 measured_yaw_rate
float64 solution_yaw_accel
float64[] footprint_x
float64[] footprint_y
float64[] footprint_radius
uint32 footprint_original_count
uint32 footprint_retained_count
uint32 footprint_solver_capacity
float64 footprint_construction_time
float64 footprint_pruning_time
uint32[] footprint_obstacle_index
uint32[] footprint_point_index
bool[] footprint_obstacle_memory
bool[] footprint_retained
float64[] footprint_a_x
float64[] footprint_a_y
float64[] footprint_a_yaw
float64[] footprint_b
float64[] footprint_slack
float64[] footprint_margin
