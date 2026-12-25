import java.util.Random
import kotlin.math.*

fun audit(): Double {
    val rng = Random(127)
    val net = Network(List(3) { Branch(4, DoubleArray(12){rng.nextDouble()}, rng) },rng)
    val v = DoubleArray(12*12*12*CHANNELS) { rng.nextGaussian()/100 }
    fun objective(): Double {
        val y = net.predict()
        return v.indices.sumOf { v[it]*y[it] }
    }
    net.predict()
    net.backward(v)
    var worst = 0.0
    fun checkOne(p: DoubleArray, g: DoubleArray, i: Int) {
        val save = p[i]
        p[i] = save+1e-5
        val plus = objective()
        p[i] = save-1e-5
        val minus = objective()
        p[i] = save
        val err = abs(g[i]-(plus-minus)/2e-5)
        worst = max(worst,err)
    }
    for (b in net.branches) for (i in b.p.indices) checkOne(b.p,b.g,i)
    for (i in net.weights.indices step 17) checkOne(net.weights,net.grad,i)
    println("Gradient check $worst")
    check(worst < 1e-6)
    return worst
}
