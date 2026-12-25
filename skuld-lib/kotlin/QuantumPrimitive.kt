package skuld

import java.util.Random
import kotlin.math.*
import to.north.yesterday.circuit.Circuit
import to.north.yesterday.circuit.extensions.*
import to.north.yesterday.simulator.StateVectorSimulator

/** A hidden layer of entangled variational circuits with a shared linear output layer.
 * Per unit: 3 state angles, 3 input centres, 3 log widths (inverse), then output weights.
 * Each circuit returns the ZZZ expectation after the data rotations.
 */
class QuantumPrimitive(val width: Int, val outputs: Int, seed: Long) {
    private val simulator = StateVectorSimulator()
    val stride = 9 + outputs
    val p = DoubleArray(width * stride)
    val grad = DoubleArray(p.size)
    var calls = 0L
        private set
    private val moments = Array(width) { DoubleArray(8) }
    private val adj = Array(width) { DoubleArray(8) }
    private val jac = Array(width) { DoubleArray(6) }
    private val hidden = DoubleArray(width)
    private val z = DoubleArray(3)
    private val rates = DoubleArray(3)
    private val products = DoubleArray(8)

    init {
        val rng = Random(seed)
        for (h in 0 until width) {
            val b = h * stride
            for (j in 0..2) {
                p[b+j] = 0.55 * rng.nextGaussian()
                p[b+3+j] = rng.nextDouble()
                p[b+6+j] = ln(2.0 + 5.0 * rng.nextDouble())
            }
            for (c in 0 until outputs) p[b+9+c] = 0.001 * rng.nextGaussian()
        }
    }

    private fun simulate(b: Int, data: DoubleArray? = null, shift: Int = -1, delta: Double = 0.0): DoubleArray {
        val circuit = Circuit(3) {
            for (j in 0..2) {
                if (j > 0) cx(j-1, j)
                ry(p[b+j] + if (j == shift) delta else 0.0, j)
            }
            if (data != null) for (j in 0..2) ry(data[j], j)
        }
        val state = simulator.run(circuit)
        calls++
        // All operations are real. Yesterday numbers wire zero as the low bit.
        return DoubleArray(8) { state.amplitude(it).real }
    }

    // mask selects X instead of Z on each wire. Compute all eight Pauli
    // expectations from the same exact state, never from the training targets.
    private fun pauli(psi: DoubleArray, mask: Int): Double {
        var e = 0.0
        for (i in 0..7) {
            val term = psi[i] * psi[i xor mask]
            e += if ((i and mask.inv()).countOneBits() % 2 == 0) term else -term
        }
        return e
    }

    fun prepare() {
        grad.fill(0.0)
        for (h in 0 until width) {
            adj[h].fill(0.0)
            val psi = simulate(h * stride)
            for (m in 0..7) moments[h][m] = pauli(psi, m)
        }
    }

    // Ry(a)† Z Ry(a) = Z cos(a) - X sin(a), a = atan(z) - pi/2.
    // The derivative w.r.t. u is rate*(Z - z X)/(1+z²)^(3/2).
    private fun unit(h: Int, x: DoubleArray, back: Double): Double {
        val b = h * stride
        var scale = 1.0
        for (j in 0..2) {
            rates[j] = exp(p[b+6+j])
            z[j] = rates[j] * (x[j] - p[b+3+j])
            val d = 1 + z[j]*z[j]
            scale *= rates[j] / (d * sqrt(d))
        }
        products[0] = scale
        for (j in 0..2) {
            val bit = 1 shl j
            for (m in 0 until bit) products[m+bit] = -z[j] * products[m]
        }
        var y = 0.0
        for (m in 0..7) {
            y += moments[h][m] * products[m]
            if (back != 0.0) adj[h][m] += back * products[m]
        }
        if (back == 0.0) for (j in 0..2) {
            val bit = 1 shl j
            var dz = -3 * z[j] * y / (1 + z[j]*z[j])
            for (m in 0..7) if (m and bit == 0) dz -= moments[h][m+bit] * products[m]
            jac[h][j] = -rates[j] * dz
            jac[h][j+3] = y + z[j] * dz
        }
        return y
    }

    fun predict(x: DoubleArray): DoubleArray {
        val result = DoubleArray(outputs)
        for (h in 0 until width) {
            hidden[h] = unit(h, x, 0.0)
            for (c in result.indices) result[c] += p[h*stride+9+c] * hidden[h]
        }
        return result
    }

    /** Accumulate immediately after predict(x). */
    fun backward(x: DoubleArray, dy: DoubleArray) {
        for (h in 0 until width) {
            val b = h * stride
            var back = 0.0
            for (c in dy.indices) {
                back += p[b+9+c] * dy[c]
                grad[b+9+c] += hidden[h] * dy[c]
            }
            for (j in 0..5) grad[b+3+j] += back * jac[h][j]
            unit(h, x, back)
        }
    }

    fun finishGradient() {
        for (h in 0 until width) for (j in 0..2) {
            val b = h * stride
            val plus = simulate(b, shift=j, delta=PI/2)
            val minus = simulate(b, shift=j, delta=-PI/2)
            for (m in 0..7) grad[b+j] += adj[h][m] * (pauli(plus,m) - pauli(minus,m)) / 2
        }
    }

    // Independent full circuits for both corner readout and derivative audit.
    fun direct(x: DoubleArray, derivative: Boolean): DoubleArray {
        val result = DoubleArray(outputs)
        for (h in 0 until width) {
            val b = h * stride
            var chain = 1.0
            val angles = DoubleArray(3) { j ->
                val s = exp(p[b+6+j])
                val t = s * (x[j] - p[b+3+j])
                chain *= s / (1 + t*t)
                atan(t) - PI/2
            }
            var value = 0.0
            if (derivative) {
                for (m in 0..7) {
                    val shifted = DoubleArray(3) { j ->
                        angles[j] + if (m and (1 shl j) == 0) PI/2 else -PI/2
                    }
                    val v = pauli(simulate(b, shifted), 0)
                    value += if (m.countOneBits() % 2 == 0) v else -v
                }
                value *= chain / 8
            } else value = pauli(simulate(b, angles), 0)
            for (c in result.indices) result[c] += value * p[b+9+c]
        }
        return result
    }
}
