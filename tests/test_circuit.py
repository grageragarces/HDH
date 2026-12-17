import pytest
from hdh.models.circuit import Circuit

class TestCircuitBasics:
    """Test basic circuit operations"""
    
    def test_empty_circuit(self):
        """Test empty circuit builds valid HDH"""
        circuit = Circuit()
        hdh = circuit.build_hdh()
        
        assert len(hdh.S) == 0
        assert len(hdh.C) == 0
    
    def test_single_gate(self):
        """Test single-qubit gate"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        hdh = circuit.build_hdh()
        
        assert hdh.get_num_qubits() == 1
        q0_nodes = [n for n in hdh.S if n.startswith("q0_")]
        assert len(q0_nodes) > 0
    
    def test_two_qubit_gate(self):
        """Test two-qubit gate"""
        circuit = Circuit()
        circuit.add_instruction("cx", [0, 1])
        hdh = circuit.build_hdh()
        
        assert hdh.get_num_qubits() == 2
        
        # Check both qubits have nodes
        assert any(n.startswith("q0_") for n in hdh.S)
        assert any(n.startswith("q1_") for n in hdh.S)

    def test_cnot_offers_three_cut_positions(self):
        """A CNOT is staged as three hyperedge layers, not one edge, so a
        partitioner can cut before it (teledata), through it (telegate) or
        after it (teledata)."""
        from hdh.passes.cut import cost

        circuit = Circuit()
        circuit.add_instruction("cx", [0, 1])
        hdh = circuit.build_hdh()

        edges = {frozenset(e): hdh.gate_name[e] for e in hdh.C}
        assert edges == {
            frozenset({"q0_t0", "q0_t1"}): "cx_stage1",
            frozenset({"q1_t0", "q1_t1"}): "cx_stage1",
            frozenset({"q0_t1", "q0_t2", "q1_t1", "q1_t2"}): "cx_stage2",
            frozenset({"q0_t2", "q0_t3"}): "cx_stage3",
            frozenset({"q1_t2", "q1_t3"}): "cx_stage3",
        }

        # Each position is a distinct one-edge cut.
        before = [{"q1_t0"}, hdh.S - {"q1_t0"}]
        through = [{n for n in hdh.S if n.startswith("q0_")},
                   {n for n in hdh.S if n.startswith("q1_")}]
        after = [{"q1_t3"}, hdh.S - {"q1_t3"}]
        assert cost(hdh, before) == (1.0, 0.0)
        assert cost(hdh, through) == (1.0, 0.0)
        assert cost(hdh, after) == (1.0, 0.0)
    
    def test_measurement(self):
        """Test measurement instruction"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("measure", [0], [0])
        hdh = circuit.build_hdh()
        
        # Check for classical node
        c_nodes = [n for n in hdh.S if n.startswith("c0_")]
        assert len(c_nodes) > 0, "Should have classical bit node"
        
        # Check for measurement edge
        measure_edges = [e for e in hdh.C 
                        if hdh.gate_name.get(e) == "measure"]
        assert len(measure_edges) > 0, "Should have measurement edge"

class TestCircuitSequences:
    """Test sequences of operations"""
    
    def test_bell_state(self):
        """Test Bell state circuit: H-CNOT"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("cx", [0, 1])
        hdh = circuit.build_hdh()
        
        assert hdh.get_num_qubits() == 2
        
        # Check edges exist for both operations
        h_edges = [e for e in hdh.C if "h" in hdh.gate_name.get(e, "")]
        cx_edges = [e for e in hdh.C if "cx" in hdh.gate_name.get(e, "")]
        
        assert len(h_edges) > 0, "Should have H gate"
        assert len(cx_edges) > 0, "Should have CX gate"
    
    def test_three_qubit_ghz(self):
        """Test GHZ state: H on q0, then two CNOTs"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("cx", [0, 1])
        circuit.add_instruction("cx", [0, 2])
        hdh = circuit.build_hdh()
        
        assert hdh.get_num_qubits() == 3
    
    def test_sequential_gates_same_qubit(self):
        """Test multiple gates on same qubit"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("x", [0])
        circuit.add_instruction("y", [0])
        circuit.add_instruction("z", [0])
        hdh = circuit.build_hdh()
        
        q0_nodes = sorted([n for n in hdh.S if n.startswith("q0_")],
                         key=lambda n: hdh.time_map[n])
        
        # Should have increasing timesteps
        times = [hdh.time_map[n] for n in q0_nodes]
        assert times == sorted(times)

class TestConditionalOperations:
    """Test classical control and conditional operations"""
    
    def test_measure_then_conditional_gate(self):
        """Test measurement followed by conditional gate"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("measure", [0], [0])
        circuit.add_instruction("x", [1], bits=[0], cond_flag="p")
        
        hdh = circuit.build_hdh()
        
        # Check for predicted/conditional edge
        predicted_edges = [e for e in hdh.C if hdh.phi[e] == "p"]
        assert len(predicted_edges) > 0, "Should have predicted edges"
    
    def test_multiple_measurements(self):
        """Test multiple measurements"""
        circuit = Circuit()
        circuit.add_instruction("h", [0])
        circuit.add_instruction("h", [1])
        circuit.add_instruction("measure", [0], [0])
        circuit.add_instruction("measure", [1], [1])
        
        hdh = circuit.build_hdh()
        
        # Check for two classical nodes
        c0_nodes = [n for n in hdh.S if n.startswith("c0_")]
        c1_nodes = [n for n in hdh.S if n.startswith("c1_")]
        
        assert len(c0_nodes) > 0
        assert len(c1_nodes) > 0

    @pytest.mark.parametrize("name, qubits", [("cx", [0, 1]), ("swap", [1, 0]), ("ccx", [2, 0, 1])])
    def test_conditional_gate_on_several_qubits_has_the_same_stages(self, name, qubits):
        """A condition adds the link to the bit, and changes nothing else (#115)."""
        bit = 3
        conditional, plain = Circuit(), Circuit()
        for circuit in (conditional, plain):
            circuit.add_instruction("measure", [3], [bit])
            circuit.add_instruction("h", [0])
            circuit.add_instruction("h", [1])
            circuit.add_instruction("h", [2])
        conditional.add_instruction(name, qubits, bits=[bit], cond_flag="p")
        plain.add_instruction(name, qubits)
        with_bit, without_bit = conditional.build_hdh(), plain.build_hdh()

        def stages(hdh):
            return {(hdh.gate_name[e], e) for e in hdh.C
                    if hdh.gate_name.get(e, "").startswith(f"{name}_stage")}

        assert stages(with_bit) == stages(without_bit)
        assert {gate: {with_bit.phi[e] for g, e in stages(with_bit) if g == gate}
                for gate, _ in stages(with_bit)} == {
            f"{name}_stage1": {"p"}, f"{name}_stage2": {"p"}, f"{name}_stage3": {"p"}}

        # The bit reaches every qubit by the time the gate itself has run.
        (stage2,) = [e for g, e in stages(with_bit) if g == f"{name}_stage2"]
        end = max(with_bit.time_map[n] for n in stage2)
        links = with_bit.C - without_bit.C
        assert {with_bit.tau[e] for e in links} == {"c"}
        assert {n for e in links for n in e if n.startswith("q")} == {f"q{q}_t{end}" for q in qubits}
        assert all(any(n.startswith(f"c{bit}_") for n in e) for e in links)

    def test_conditional_gate_runs_as_soon_as_its_bit_is_known(self):
        circuit = Circuit()
        for _ in range(4):
            circuit.add_instruction("h", [2])
        circuit.add_instruction("measure", [2], [0])
        circuit.add_instruction("cx", [0, 1], bits=[0], cond_flag="p")
        hdh = circuit.build_hdh()

        for edge in hdh.C:
            if hdh.tau[edge] == "c" and hdh.gate_name.get(edge) == "cx":
                (bit,) = [n for n in edge if n.startswith("c")]
                (qubit,) = [n for n in edge if n.startswith("q")]
                assert hdh.time_map[qubit] == hdh.time_map[bit] + 1
