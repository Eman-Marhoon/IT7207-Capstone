# Data Dictionary — AI4I 2020 Predictive Maintenance Pipeline

| Feature | Type | Unit / Values | Role |
| :--- | :--- | :--- | :--- |
| `Type` | Categorical | `L` (0), `M` (1), `H` (2) | Input Feature |
| `Air_temperature_K` | Float (`float32`) | Kelvin (K) | Input Feature |
| `Process_temperature_K` | Float (`float32`) | Kelvin (K) | Input Feature |
| `Rotational_speed_rpm` | Float (`float32`) | RPM | Input Feature |
| `Torque_Nm` | Float (`float32`) | Newton-meters (Nm) | Input Feature |
| `Tool_wear_min` | Float (`float32`) | Minutes (min) | Input Feature |
| `Machine_failure` | Binary | `0` (Normal), `1` (Failure) | Target Label |

*Excluded columns:* `UDI`, `Product ID` (identifiers), and `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (failure-mode indicators excluded to prevent target leakage).
