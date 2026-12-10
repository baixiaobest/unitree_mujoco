# Physical returns deskewed into base_link at scan.header.stamp.
# Origins and endpoints are paired XYZ triplets, not synthetic no-return bins.
# A non-finite origin means the endpoint is real but cannot prove free space.
CbfScan3D scan
float64 capture_fov_deg
float32[] origins_xyz
float32[] endpoints_xyz
