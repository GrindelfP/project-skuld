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

private fun target(u: Double, v: Double, w: Double): DoubleArray {
    val x = u
    val y = (1 - x) * v
    val z = 1 - x - y
    val d = massSquared + pp * x * y + p1 * (x + y) * z
    val r2 = p1 * (x * x + y * y) - x * y * (pp - 2 * p1)
    val t = expm1(logRange * w)
    val q = t / (1 + t)
    // The log Jacobian cancels one denominator factor since n = m + 1.
    val base = (1 - x) * logRange * q *
        exp((-t * d - q * r2).coerceIn(-500.0, 500.0))
    return doubleArrayOf(base, base*y, base*x, base*x*y,
                         base*q, base*q*y, base*q*x, base*q*x*y)
}

private fun sample(n: Int, rng: Random) = DoubleArray(n) {
    val u = (it+0.15+0.7*rng.nextDouble())/n
    (1-cos(PI*u))/2
}

private fun targets(axes: List<DoubleArray>): DoubleArray {
    val result = DoubleArray(axes.fold(CHANNELS){ a,x -> a*x.size })
    var i = 0
    for (u in axes[0]) for (v in axes[1]) for (w in axes[2]) {
        target(u,v,w).copyInto(result,i)
        i += CHANNELS
    }
    return result
}

private fun validate(net: Network, axes: List<DoubleArray>): DoubleArray {
    val prediction = net.infer(axes)
    val y = targets(axes)
    val sq = DoubleArray(CHANNELS)
    val den = DoubleArray(CHANNELS)
    for (i in y.indices) {
        val c = i%CHANNELS
        sq[c] += (prediction[i]-y[i]).pow(2)
        den[c] += y[i]*y[i]
    }
    return DoubleArray(CHANNELS){sqrt(sq[it]/den[it])}
}

private fun train(seed: Long, out: Path, audit: Double): DoubleArray {
    println("Training seed $seed")
    val start = System.nanoTime()
    val rng = Random(seed)
    val sizes = intArrayOf(60,44,46)
    val branches = sizes.map { Branch(it, sample(it*2,rng),rng) }
    val net = Network(branches,rng)
    val initial = net.angles()
    val initialW = net.weights.copyOf()
    val truth = targets(branches.map { it.x })
    val validation = List(3){DoubleArray(32){rng.nextDouble()}}
    val log = mutableListOf("step,rmse,validation_max_relative_l2,net_change")
    val steps = 160
    val optim = branches.map { Adam(it.p.size) }
    val masks = Random(seed+303)
    for (step in 0..steps) {
        val y = net.predict()
        var mse = 0.0
        for (i in y.indices) {
            val e = y[i]-truth[i]
            mse += e*e
            y[i] = if (masks.nextInt(4)==0) 0.0 else e / sqrt(1+e*e) * (CHANNELS/(0.75*truth.size))
        }
        val err = sqrt(mse/y.size)
        check(err.isFinite())
        val score = if (step%5==0 || step==steps) validate(net,validation).max().toString() else ""
        val now = net.angles()
        val change = sqrt(initial.indices.sumOf { (now[it]-initial[it]).pow(2) })
        log.add("$step,$err,$score,$change")
        if (step%20==0) println(log.last())
        if (step == steps) break
        net.backward(y)
        for ((index,b) in branches.withIndex()) optim[index].update(step+1,b)
        for (i in net.weights.indices) net.weights[i] -= 0.75*net.grad[i]
    }
    for (b in branches) b.checkShift(0.327)
    val testRng = Random(9876)
    val test = List(3) { DoubleArray(57) { testRng.nextDouble() } }
    val errors = validate(net,test)
    val estimates = corners(net)
    val now = net.angles()
    val stats = mutableListOf("group,count,changed,l2_displacement")
    fun record(name:String, before:DoubleArray, after:DoubleArray, first:Int, stride:Int) {
        var changed = 0
        var sum = 0.0
        var n = 0
        for (i in first until before.size step stride) {
            val d = after[i]-before[i]
            check(d.isFinite())
            if (d!=0.0) changed++
            sum += d*d
            n++
        }
        stats.add("$name,$n,$changed,${sqrt(sum)}")
        check(n == changed) { "Unchanged parameters: $name, ${n-changed}" }
    }
    record("state",initial,now,0,3)
    record("readout_angle",initial,now,1,3)
    record("input_slope",initial,now,2,3)
    record("output",initialW,net.weights,0,1)
    Files.createDirectories(out)
    Files.write(out.resolve("training.csv"),log)
    Files.write(out.resolve("parameter-audit.csv"),stats)
    save(out,net,estimates,errors)
    val calls = branches.sumOf { it.calls }
    var offset = 0
    for (b in branches) {
        for (i in b.p.indices) if (i%3 != 2) b.p[i] = initial[offset+i]
        offset += b.p.size
        b.forward()
    }
    val resetAngles = validate(net,test)
    offset = 0
    for (b in branches) {
        initial.copyInto(b.p,0,offset,offset+b.p.size)
        offset += b.p.size
        b.forward()
    }
    val reset = validate(net,test)
    Files.write(out.resolve("reset.csv"),listOf("integral,trained_l2,initial_angles_l2,initial_branch_l2") +
        errors.indices.map { "I_${it+1},${errors[it]},${resetAngles[it]},${reset[it]}" })
    val elapsed = (System.nanoTime()-start)/1e9
    println("seed=$seed elapsed=$elapsed max test L2=${errors.max()} reset mean=${reset.average()}")
    Files.writeString(out.resolve("run.json"), """{
      "seed": $seed, "widths": ${sizes.contentToString()}, "steps": $steps,
      "training_sites": ${truth.size/CHANNELS}, "test_sites": 185193,
      "parameters": ${net.weights.size+initial.size}, "gradient_audit": $audit,
      "calls": $calls, "seconds": $elapsed, "max_test_l2": ${errors.max()}
    }
    """.trimIndent()+"\n")
    return estimates
}

private class Adam(n: Int) {
    private val m = DoubleArray(n)
    private val v = DoubleArray(n)
    fun update(t: Int,b: Branch) {
        val lr = 0.007 * exp(-0.080*t) * sqrt(1 - 0.999.pow(t))/(1-0.9.pow(t))
        for (i in b.p.indices) {
            val g = b.g[i]
            m[i] = 0.9*m[i]+0.1*g
            v[i] = 0.999*v[i]+0.001*g*g
            b.p[i] -= lr*m[i]/(sqrt(v[i])+1e-13)
        }
    }
}

fun corners(net: Network): DoubleArray {
    val y = net.infer(List(3) { doubleArrayOf(0.0,1.0) },true)
    check(y.take(7*CHANNELS).all { it == 0.0 })
    return DoubleArray(CHANNELS) { c ->
        (0..7).sumOf { i -> (if (i.countOneBits()%2==0) -1.0 else 1.0)*y[i*CHANNELS+c] }
    }
}

fun main(args: Array<String>) {
    val root = get_mirror_path(Path.of(args[0]).toRealPath(),"results")
    val seeds = listOf(1701L,1702L,1703L,42L)
    when (args.getOrNull(1)) {
        null -> {
            val check = audit()
            for (seed in seeds) train(seed,root.resolve("seed-$seed"),check)
        }
        "--score" -> score(root,seeds)
        else -> error("Expected no options or --score")
    }
}
