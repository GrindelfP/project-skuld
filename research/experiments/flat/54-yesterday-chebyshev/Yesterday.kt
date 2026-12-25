import kotlin.math.*
import to.north.yesterday.circuit.Circuit
import to.north.yesterday.circuit.extensions.*
import to.north.yesterday.simulator.StateVectorSimulator

private val simulator = StateVectorSimulator()
var calls = 0L
    private set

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
    calls++
    val state = simulator.run(circuit)
    var z = 0.0
    for (i in 0 until 8) z += state.probability(i) - state.probability(i + 8)
    return z
}

// Columns are derivatives of T_k(2u-1)/(2k). Factorisation lets us cache
// this one-axis shift rule instead of evaluating every 3D shifted circuit.
fun features(u: Double, degree: Int): DoubleArray {
    val x = 2 * u - 1
    require(abs(x) < 1.0)
    val angle = acos(x)
    val values = DoubleArray(degree) { index ->
        val a = (index + 1) * angle
        val minus = expectation(a - PI / 2, 0.0, 0.0, 0.0)
        val plus = expectation(a + PI / 2, 0.0, 0.0, 0.0)
        (minus - plus) / (2 * sqrt(1 - x * x))
    }
    check(abs(values[0] - 1) < 1e-11 && abs(values[1] - 2 * x) < 1e-11)
    return values
}

fun corners(i: Int, j: Int, k: Int, theta: Double): Double {
    var sum = 0.0
    for (mask in 0..7) {
        val z = expectation(
            if (mask and 1 == 0) 0.0 else i * PI,
            if (mask and 2 == 0) 0.0 else j * PI,
            if (mask and 4 == 0) 0.0 else k * PI,
            theta
        )
        sum += if (mask.countOneBits() % 2 == 0) z else -z
    }
    return sum / (8.0 * i * j * k)
}
