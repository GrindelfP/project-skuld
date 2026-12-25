import java.io.DataInputStream
import java.io.DataOutputStream
import kotlin.math.*
import to.north.yesterday.circuit.Circuit
import to.north.yesterday.circuit.extensions.*
import to.north.yesterday.simulator.StateVectorSimulator

private val simulator = StateVectorSimulator()

// The fourth wire starts in Ry(theta)|0>. Each active input flips its Z sign.
// Thus <Z3> = cos(theta) cos(a) cos(b) cos(c), including entangled states.
private fun expectation(a: Double, b: Double, c: Double, theta: Double): Double {
    val circuit = Circuit(4) {
        ry(a, 0)
        ry(b, 1)
        ry(c, 2)
        ry(theta, 3)
        cx(0, 3)
        cx(1, 3)
        cx(2, 3)
    }
    val state = simulator.run(circuit)
    var z = 0.0
    for (i in 0 until 8) z += state.probability(i) - state.probability(i + 8)
    return z
}

// Columns are derivatives of T_k(2u-1)/(2k). Factorisation lets us cache
// this one-axis shift rule instead of evaluating every 3D shifted circuit.
private fun features(input: DataInputStream, output: DataOutputStream) {
    val rows = input.readInt()
    val degree = input.readInt()
    repeat(rows) {
        val x = 2 * input.readDouble() - 1
        require(abs(x) < 1.0)
        val angle = acos(x)
        for (k in 1..degree) {
            val minus = expectation(k * angle - PI / 2, 0.0, 0.0, 0.0)
            val plus = expectation(k * angle + PI / 2, 0.0, 0.0, 0.0)
            output.writeDouble((minus - plus) / (2 * sqrt(1 - x * x)))
        }
    }
}

private fun corners(input: DataInputStream, output: DataOutputStream) {
    val modes = input.readInt()
    val channels = input.readInt()
    repeat(modes) {
        val i = input.readInt()
        val j = input.readInt()
        val k = input.readInt()
        repeat(channels) {
            val theta = input.readDouble()
            var sum = 0.0
            // A set bit selects the lower endpoint, acos(-1) = pi.
            for (mask in 0..7) {
                val z = expectation(
                    if (mask and 1 == 0) 0.0 else i * PI,
                    if (mask and 2 == 0) 0.0 else j * PI,
                    if (mask and 4 == 0) 0.0 else k * PI,
                    theta
                )
                sum += if (mask.countOneBits() % 2 == 0) z else -z
            }
            output.writeDouble(sum / (8.0 * i * j * k))
        }
    }
}

// Big-endian binary protocol. Keep stdout reserved for doubles.
fun main(args: Array<String>) {
    val input = DataInputStream(System.`in`.buffered())
    val output = DataOutputStream(System.out.buffered())
    when (args.single()) {
        "features" -> features(input, output)
        "corners" -> corners(input, output)
        else -> error("Expected features or corners")
    }
    check(input.read() == -1)
    output.flush()
}
