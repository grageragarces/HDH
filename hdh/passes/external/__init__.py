"""External SOTA DQC, circuit-cutting, and hypergraph partitioner integrations.

Internal HDH cutters and native hypergraph/DAG backends operate directly on
``HDH`` across all computation models (Circuit, MBQC, QW, QCA, Hamilton).
External DQC and circuit-cutting libraries operate strictly on translated
quantum circuits (either via optional extras or isolated subprocess
environments) and are guarded by ``ensure_circuit_hdh``.
"""

from .schema import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    audit_partition_capacity,
    audit_wire_bins_capacity,
    ensure_circuit_hdh,
    export_freight_netl,
    export_hdh_dag_dot,
    export_hdh_dhgr,
    export_hgr,
    export_patoh,
    export_scotch_arch,
    export_scotch_graph,
    extract_qubit_hypergraph,
    extract_qubit_interaction_graph,
    hdh_to_qasm2,
    hdh_to_qiskit_circuit,
    is_circuit_hdh,
    qubit_assignment_to_hdh_partitions,
    score_hdh_partitions,
)
from .runner import (
    CutterSpec,
    build_circuit_worker_payload,
    cutter_status,
    get_cutter,
    list_cutters,
    register_cutter,
    resolve_isolated_env_python,
    resolve_worker_script,
    run_cutter,
    run_isolated_worker,
)
from .internal_adapters import register_internal_cutters
from .native_partitioners import register_native_partitioners
from .circuit_adapters import register_circuit_adapters
from .isolated_adapters import register_isolated_adapters

register_internal_cutters()
register_native_partitioners()
register_circuit_adapters()
register_isolated_adapters()

__all__ = [
    "ComparisonResult",
    "CutterCategory",
    "CutterSpec",
    "HardwareSpec",
    "audit_partition_capacity",
    "audit_wire_bins_capacity",
    "build_circuit_worker_payload",
    "cutter_status",
    "ensure_circuit_hdh",
    "export_freight_netl",
    "export_hdh_dag_dot",
    "export_hdh_dhgr",
    "export_hgr",
    "export_patoh",
    "export_scotch_arch",
    "export_scotch_graph",
    "extract_qubit_hypergraph",
    "extract_qubit_interaction_graph",
    "get_cutter",
    "hdh_to_qasm2",
    "hdh_to_qiskit_circuit",
    "is_circuit_hdh",
    "list_cutters",
    "qubit_assignment_to_hdh_partitions",
    "register_cutter",
    "resolve_isolated_env_python",
    "resolve_worker_script",
    "run_cutter",
    "run_isolated_worker",
    "score_hdh_partitions",
]
