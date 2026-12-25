import org.apache.commons.math3.random.SobolSequenceGenerator
import java.nio.file.Files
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

private const val SEED = 42L
private const val BATCH = 256
private fun point(r: Random) = DoubleArray(3) { r.nextDouble() }
private fun values(x: DoubleArray) = target(x[0], x[1], x[2])

// Separate tiny model. Check every gradient against a central difference
// through the full Yesterday circuits, including all three input shifts.
private fun audit(): Double {
    val net = QuantumPrimitive(2, CHANNELS, SEED)
    val x = doubleArrayOf(0.41, 0.63, 0.51)
    val dy = DoubleArray(CHANNELS) { (it + 1) / 8.0 }
    net.prepare()
    val y = net.predict(x)
    net.backward(dy)
    net.finishGradient()
    val direct = net.direct(x, true)
    check(y.indices.all { abs(y[it]-direct[it]) < 1e-10 })
    fun objective() = net.direct(x, true).mapIndexed { i,v -> v * dy[i] }.sum()
    val maxError = net.p.indices.maxOf { i ->
        val old = net.p[i]
        net.p[i] = old + 1e-6
        val plus = objective()
        net.p[i] = old - 1e-6
        val minus = objective()
        net.p[i] = old
        abs(net.grad[i] - (plus-minus)/2e-6)
    }
    check(maxError < 1e-7) { "Invalid gradient: $maxError" }
    return maxError
}

private class Adam(val net: QuantumPrimitive) {
    private val m = DoubleArray(net.p.size)
    private val v = DoubleArray(m.size)
    fun update(step: Int, decay: Double) {
        val correction = sqrt(1-0.999.pow(step)) / (1-0.9.pow(step))
        for (i in m.indices) {
            val g = net.grad[i]
            check(g.isFinite())
            m[i] = 0.9*m[i] + 0.1*g
            v[i] = 0.999*v[i] + 0.001*g*g
            val rate = when (i % net.stride) {
                in 0..2 -> 0.012
                in 3..5 -> 0.004
                in 6..8 -> 0.008
                else -> 0.0009
            }
            net.p[i] -= rate * decay * correction * m[i] / (sqrt(v[i]) + 1e-10)
        }
    }
}

fun defects(net: QuantumPrimitive, scales: DoubleArray, n: Int, seed: Long): DoubleArray {
    net.prepare()
    val rng = Random(seed)
    val err = DoubleArray(CHANNELS)
    val norm = DoubleArray(CHANNELS)
    repeat(n) {
        val x = point(rng)
        val f = values(x)
        val pred = net.predict(x)
        for (c in f.indices) {
            err[c] += (pred[c]*scales[c] - f[c]).pow(2)
            norm[c] += f[c]*f[c]
        }
    }
    return DoubleArray(CHANNELS) { sqrt(err[it]/norm[it]) }
}

fun main(args: Array<String>) {
    require(args.size == 1 || (args.size == 2 && args[1] == "--smoke"))
    val start = System.nanoTime()
    val smoke = args.size == 2
    val steps = if (smoke) 20 else 10240
    val net = QuantumPrimitive(if (smoke) 8 else 96, CHANNELS, SEED)
    val initial = net.p.copyOf()
    val auditError = audit()
    println("Gradient audit max absolute error: $auditError")
    val root = get_mirror_path(Path.of(args[0]).toRealPath(), "results")
    val out = if (smoke) Files.createDirectories(root.resolve("smoke")) else root
    val rng = Random(SEED + 1)
    val opt = Adam(net)
    val sequence = SobolSequenceGenerator(3)
    val shift = point(Random(SEED + 2))
    val average = DoubleArray(net.p.size)
    val window = if (smoke) 4 else 512
    val scales = DoubleArray(CHANNELS)
    repeat(2048) {
        val f = values(point(rng))
        for (c in f.indices) scales[c] += f[c]*f[c]
    }
    for (c in scales.indices) scales[c] = sqrt(scales[c]/2048)
    val initialError = defects(net, scales, 4096, 5678).average()
    println("Initial mean validation relative L2: $initialError")
    Files.newBufferedWriter(out.resolve("training.csv")).use { log ->
        log.appendLine("step,lr_factor,batch_mse,validation_mean_relative_l2,angle_l2_change")
        for (step in 1..steps) {
            net.prepare()
            var loss = 0.0
            repeat(BATCH) {
                val x = sequence.nextVector()
                for (j in 0..2) x[j] = (x[j] + shift[j]) % 1.0
                val f = values(x)
                val dy = net.predict(x)
                for (c in dy.indices) {
                    val e = dy[c] - f[c]/scales[c]
                    loss += e*e
                    dy[c] = 2*e/(BATCH*CHANNELS)
                }
                net.backward(dy)
            }
            net.finishGradient()
            val decay = 0.0005 + 0.9995 * (1 + cos(PI*step/steps))/2
            opt.update(step, decay)
            if (step > steps - window) {
                val count = step - (steps - window)
                for (i in average.indices) average[i] += (net.p[i] - average[i]) / count
                if (step == steps) average.copyInto(net.p)
            }
            val change = sqrt(net.p.indices.filter { it % net.stride < 3 }.sumOf {
                (net.p[it] - initial[it]).pow(2)
            })
            val score = if (step % 500 == 0 || step == steps || step == 1)
                defects(net, scales, 4096, 5678).average().toString() else ""
            if (score.isNotEmpty()) println("step=$step validation=$score angleChange=$change")
            log.appendLine("$step,$decay,${loss/(BATCH*CHANNELS)},$score,$change")
        }
    }
    val changed = net.p.indices.count { it % net.stride < 3 && abs(net.p[it]-initial[it]) > 1e-8 }
    check(changed == 3 * net.width)
    val errors = defects(net, scales, 16384, 9876)
    val probe = doubleArrayOf(0.39, 0.75, 0.46)
    val fast = net.predict(probe)
    val full = net.direct(probe, true)
    check(fast.indices.all { abs(fast[it]-full[it]) < 1e-10 })
    val estimates = DoubleArray(CHANNELS)
    for (mask in 0..7) {
        val x = DoubleArray(3) { if (mask and (1 shl it) == 0) 1.0 else 0.0 }
        val y = net.direct(x, false)
        val sign = if (mask.countOneBits() % 2 == 0) 1 else -1
        for (c in y.indices) estimates[c] += sign * scales[c] * y[c]
    }
    val metadata = """
          "seed": $SEED, "width": ${net.width}, "batch": $BATCH, "steps": $steps,
          "sampling": "shifted Sobol", "shift_seed": 44, "averaged_steps": $window,
          "parameters": ${net.p.size}, "changed_state_angles": $changed,
          "gradient_check_max_abs": $auditError, "initial_validation_l2": $initialError,
          "test_sites": 16384, "model_circuit_calls": ${net.calls},
          "elapsed_seconds": ${(System.nanoTime()-start)/1e9},
    """.trimIndent()
    report(root, out, net, scales, estimates, errors, metadata)
}
