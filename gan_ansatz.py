import logging
import matplotlib
matplotlib.use("Agg")
from qiskit.circuit.library import TwoLocal

logging.basicConfig(level=logging.INFO, format="%(asctime)s  [%(levelname)s]  %(message)s")
log = logging.getLogger(__name__)

def build_qgan_generator(num_qubits: int = 3, reps: int = 2):
    """
    Constructs a typical Quantum Generative Adversarial Network (QGAN) generator ansatz.
    Uses alternating Ry and Rz rotation layers with CZ entanglement.
    """
    log.info(f"Building QGAN Generator Ansatz ({num_qubits} qubits, {reps} reps)...")
    ansatz = TwoLocal(
        num_qubits=num_qubits,
        rotation_blocks=['ry', 'rz'],
        entanglement_blocks='cz',
        entanglement='linear',
        reps=reps,
        parameter_prefix='θ'
    )
    
    return ansatz

def main():
    ansatz = build_qgan_generator(num_qubits=3, reps=2)
    
    # Print basic info
    log.info(f"Ansatz parameterized by {ansatz.num_parameters} parameters.")
    log.info(f"Depth: {ansatz.depth()}")
    
    # Save the circuit diagram
    img_file = "gan_ansatz_circuit.png"
    try:
        ansatz.decompose().draw(output="mpl", filename=img_file)
        log.info(f"Successfully generated and saved QGAN Ansatz diagram to {img_file}")
    except Exception as e:
        log.warning(f"Could not save matplotlib circuit diagram: {e}")

if __name__ == "__main__":
    main()
