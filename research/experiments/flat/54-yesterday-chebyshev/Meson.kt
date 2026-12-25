import org.apache.commons.math3.linear.MatrixUtils
import org.apache.commons.math3.linear.SingularValueDecomposition
import java.nio.file.Path
import java.util.Random
import kotlin.math.*

const val CHANNELS = 8
const val T_MAX = 80.0
private val logRange = ln(1 + T_MAX)
private const val massSquared = 0.3 * 0.3
private const val p1 = -0.14 * 0.14
private const val pp = -0.70 * 0.70

// Channel order matches PARAM_SETS in research/physics.py.
fun parameters(channel: Int): List<Int> {
    val m = 1 + channel / 4
    return listOf(channel / 2 % 2, channel % 2, m, m + 1)
}

private fun korobov(u: Double) = u * u * (3 - 2 * u)
private fun weight(u: Double) = 6 * u * (1 - u)

// All masses and both external virtualities coincide in this benchmark.
private fun target(u: Double, v: Double, w: Double): DoubleArray {
    val x = korobov(u)
    val y = (1 - x) * korobov(v)
    val z = 1 - x - y
    val d = massSquared + pp * x * y + p1 * (x + y) * z
    val r2 = p1 * (x * x + y * y) - x * y * (pp - 2 * p1)
    val t = expm1(logRange * w)
    val q = t / (1 + t)
    // The log Jacobian cancels one denominator factor since n = m + 1.
    val base = (1 - x) * weight(u) * weight(v) * logRange * q *
        exp((-t * d - q * r2).coerceIn(-500.0, 500.0))
    return doubleArrayOf(base, base*y, base*x, base*x*y,
                         base*q, base*q*y, base*q*x, base*q*x*y)
}

class Profile(val smoke: Boolean) {
    val degrees = if (smoke) intArrayOf(6, 6, 6) else intArrayOf(64, 48, 48)
    val sizes = if (smoke) intArrayOf(10, 10, 10) else intArrayOf(80, 64, 64)
    val validation = if (smoke) 32 else 512
    val conditions = DoubleArray(3)
    val sites = sizes.reduce(Int::times)
}

// Row-major tensor [x,y,z,channel]. Apply a small pseudoinverse to one
// axis at a time without constructing the 3D Kronecker design matrix.
private fun transform(data: DoubleArray, rows: Int, stride: Int,
                      inverse: Array<DoubleArray>): DoubleArray {
    val blocks = data.size / (rows * stride)
    val out = DoubleArray(blocks * inverse.size * stride)
    for (block in 0 until blocks) for ((col, weights) in inverse.withIndex()) {
        val dst = (block * inverse.size + col) * stride
        for (r in 0 until rows) {
            val src = (block * rows + r) * stride
            val factor = weights[r]
            for (s in 0 until stride) out[dst + s] += factor * data[src + s]
        }
    }
    return out
}

private fun fit(profile: Profile): DoubleArray {
    val axes = profile.sizes.map { n ->
        DoubleArray(n) { (1 + cos(PI * (it + 0.5) / n)) / 2 }
    }
    var data = DoubleArray(profile.sites * CHANNELS)
    var offset = 0
    for (x in axes[0]) for (y in axes[1]) for (z in axes[2]) {
        target(x, y, z).copyInto(data, offset)
        offset += CHANNELS
    }
    check(data.all(Double::isFinite))
    var stride = data.size
    for ((axis, nodes) in axes.withIndex()) {
        stride /= nodes.size
        val degree = profile.degrees[axis]
        val design = Array(nodes.size) { features(nodes[it], degree) }
        val svd = SingularValueDecomposition(MatrixUtils.createRealMatrix(design))
        check(svd.rank == degree) { "Rank-deficient design on axis $axis" }
        profile.conditions[axis] = svd.conditionNumber
        data = transform(data, nodes.size, stride, svd.solver.inverse.data)
    }
    return data
}

private fun validate(profile: Profile, model: DoubleArray): DoubleArray {
    val random = Random(42)
    val error = DoubleArray(CHANNELS)
    val norm = DoubleArray(CHANNELS)
    repeat(profile.validation) {
        val point = DoubleArray(3) { random.nextDouble() }
        val truth = target(point[0], point[1], point[2])
        var pred = model
        for (axis in 0..2) {
            val n = profile.degrees[axis]
            pred = transform(pred, n, pred.size / n, arrayOf(features(point[axis], n)))
        }
        for (c in truth.indices) {
            error[c] += (pred[c] - truth[c]).pow(2)
            norm[c] += truth[c] * truth[c]
        }
    }
    return DoubleArray(CHANNELS) { sqrt(error[it] / norm[it]) }
}

private class Sum {
    var value = 0.0
        private set
    private var correction = 0.0
    fun add(term: Double) {
        val y = term - correction
        val next = value + y
        correction = (next - value) - y
        value = next
    }
}

private fun readout(profile: Profile, model: DoubleArray): DoubleArray {
    val (nx, ny, nz) = profile.degrees
    val sums = Array(CHANNELS) { Sum() }
    val control = Array(CHANNELS) { Sum() }
    // Opposite faces cancel whenever any degree is even.
    for (i in 1..nx step 2) for (j in 1..ny step 2) for (k in 1..nz step 2) {
        val start = (((i - 1) * ny + j - 1) * nz + k - 1) * CHANNELS
        val scale = sums.indices.maxOf { abs(model[start + it]) }
        if (scale == 0.0) continue
        for (c in sums.indices) {
            val coefficient = model[start + c]
            val theta = acos((coefficient / scale).coerceIn(-1.0, 1.0))
            sums[c].add(scale * corners(i, j, k, theta))
            control[c].add(coefficient / (i * j * k))
        }
    }
    return DoubleArray(CHANNELS) {
        val estimate = sums[it].value
        check(abs(estimate - control[it].value) <= 2e-13 + 2e-11 * abs(control[it].value))
        estimate
    }
}

fun main(args: Array<String>) {
    require(args.size == 1 || (args.size == 2 && args[1] == "--smoke"))
    val source = Path.of(args[0]).toRealPath()
    val profile = Profile(args.size == 2)
    val start = System.nanoTime()
    println("Fitting on ${profile.sites} points")
    val model = fit(profile)
    val defects = validate(profile, model)
    check(defects.all(Double::isFinite))
    println("Evaluating Yesterday corner sums")
    val estimates = readout(profile, model)
    report(source, profile, model, estimates, defects, (System.nanoTime() - start) / 1e9)
}
