import java.util.Random
import kotlin.math.*
import to.north.yesterday.circuit.Circuit
import to.north.yesterday.circuit.extensions.*
import to.north.yesterday.simulator.StateVectorSimulator

// One branch per coordinate. Each neuron owns a trainable state angle,
// measurement angle and input slope. No sample values enter normalisation.
class Branch(val width: Int, val x: DoubleArray, rng: Random) {
    private val sim = StateVectorSimulator()
    var calls = 0L
    val p = DoubleArray(3*width)
    val g = DoubleArray(p.size)
    private val norm = DoubleArray(width)
    private val mix = Array(width) { DoubleArray(width) }
    val activations = Array(width) { DoubleArray(x.size) }
    private val a = DoubleArray(width)
    private val b = DoubleArray(width)
    init {
        for (i in 0 until width) {
            p[3*i] = 0.85 + 0.5*rng.nextDouble()
            p[3*i+1] = (if (i%2==0) PI/2 else 0.0) + 0.26*(rng.nextDouble()-0.5)
            p[3*i+2] = (i+0.45+0.32*rng.nextDouble())*1.86
        }
    }

    // Z tensor Z on the complete circuit. All gate angles in the network
    // are trained. Shifting the data angle implements its input derivative.
    private fun circuit(i: Int, angle: Double, dt: Double=0.0, db: Double=0.0): Double {
        val circuit = Circuit(2) {
            ry(p[3*i]+dt, 0)
            cx(0,1)
            ry(p[3*i+1]+db, 0)
            ry(angle,1)
        }
        val state = sim.run(circuit)
        calls++
        return state.probability(0)+state.probability(3)-state.probability(1)-state.probability(2)
    }

    // For one data gate, <ZZ> = a cos(angle) + b sin(angle).
    // a and b are measured again after each update of the variational state.
    private fun feature(i: Int, u: Double): Double {
        val w = p[3*i+2]
        val t = w*(u-0.5)
        return w*(b[i]*cos(t)-a[i]*sin(t))
    }

    fun forward() {
        val n = x.size
        for (i in 0 until width) {
            a[i] = circuit(i,0.0)
            b[i] = circuit(i,PI/2)
            val y = activations[i]
            for (s in x.indices) y[s] = feature(i,x[s])
            // Differentiable feature decorrelation on the batch. The mixing
            // statistics also act on primitives when evaluating the corners.
            mix[i].fill(0.0)
            repeat(2) {
                for (j in 0 until i) {
                    val q = activations[j]
                    var r = 0.0
                    for (s in x.indices) r += y[s]*q[s]
                    r /= n
                    mix[i][j] += r
                    for (s in x.indices) y[s] -= r*q[s]
                }
            }
            norm[i] = sqrt(y.sumOf { it*it } / n)
            check(norm[i] > 1e-14)
            for (s in x.indices) y[s] /= norm[i]
        }
    }

    fun infer(u: Double, primitive: Boolean): DoubleArray {
        val y = DoubleArray(width)
        for (i in y.indices) {
            // Subtract the lower-face constant BEFORE decorrelation to avoid
            // catastrophic cancellation of unconstrained primitive offsets.
            var v = if (primitive) circuit(i, p[3*i+2]*(u-0.5)) - circuit(i,-0.5*p[3*i+2]) else feature(i,u)
            for (j in 0 until i) v -= mix[i][j]*y[j]
            y[i] = v/norm[i]
        }
        return y
    }

    fun checkShift(u: Double) {
        for (i in 0 until width) {
            val w = p[3*i+2]
            val t = w*(u-0.5)
            val ref = w*(circuit(i,t+PI/2)-circuit(i,t-PI/2))/2
            check(abs(feature(i,u)-ref) < 1e-10)
        }
    }

    // Reverse the batch normalisation. For raw column v_i = sum_j q_j R_ji,
    // q_j^T q_i = n delta_ij. Account for both q_i and earlier q_j.
    fun backward(d: Array<DoubleArray>) {
        for (i in width-1 downTo 0) {
            val v = d[i]
            for (j in 0..i) {
                val q = activations[j]
                var proj = 0.0
                for (s in x.indices) proj += v[s]*q[s]
                proj /= x.size
                for (s in x.indices) {
                    v[s] -= proj*q[s]
                    if (j<i) d[j][s] -= proj*activations[i][s]
                }
            }
            for (s in x.indices) v[s] /= norm[i]
            for (j in 0 until i) for (s in x.indices) d[j][s] -= mix[i][j]*v[s]
            var da = 0.0
            var db = 0.0
            var dw = 0.0
            val w = p[3*i+2]
            for (s in x.indices) {
                val t = w*(x[s]-0.5)
                val c = cos(t)
                val r = sin(t)
                da -= v[s]*w*r
                db += v[s]*w*c
                dw += v[s]*(b[i]*c-a[i]*r-t*(a[i]*c+b[i]*r))
            }
            fun pull(dt: Double, dbias: Double) =
                da*circuit(i,0.0,dt,dbias) + db*circuit(i,PI/2,dt,dbias)
            g[3*i] = (pull(PI/2,0.0)-pull(-PI/2,0.0))/2
            g[3*i+1] = (pull(0.0,PI/2)-pull(0.0,-PI/2))/2
            g[3*i+2] = dw
        }
    }
}
