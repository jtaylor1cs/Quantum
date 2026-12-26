from qiskit import QuantumCircuit
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.executor_sampler import Sampler

# Connect to IBM Quantum
service = QiskitRuntimeService()

# # Select an available quantum computer
backend = service.least_busy(
    operational=True,
    simulator=False
)

# backend = AerSimulator() # use a simulator for testing purposes

print("Quantum computer:", backend.name)

# Create our Bell-state circuit
qc = QuantumCircuit(2)

qc.h(0)
qc.cx(0, 1)
qc.measure_all()

# Convert circuit for the selected hardware
pm = generate_preset_pass_manager(
    backend=backend,
    optimization_level=1
)

isa_circuit = pm.run(qc)

# Run on a real quantum computer
sampler = Sampler(mode=backend)

job = sampler.run([isa_circuit], shots=1024)

print("Job ID:", job.job_id())

# Get measurement results
result = job.result()
counts = result[0].data.meas.get_counts()

print("Results:", counts)


# ## Simulation with AerSimulator

# backend = AerSimulator() # use a simulator for testing purposes

# # Create our Bell-state circuit
# qc = QuantumCircuit(2)

# qc.h(0)
# qc.cx(0, 1)
# qc.measure_all()

# sampler = Sampler(mode=backend)

# isa_circuit = pm.run(qc)

# job = backend.run(qc, shots=1024)

# # Get measurement results
# result = job.result()
# counts = result.get_counts()

# print("Results:", counts)
# plot_histogram(counts)
