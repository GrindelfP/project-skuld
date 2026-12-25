import java.lang.foreign.*
import java.lang.invoke.MethodHandle
import java.util.Random
import kotlin.math.*

// Dense forward/backprop products only. No factorisation or linear solver.
private object Dense {
    private val I = ValueLayout.JAVA_INT
    private val D = ValueLayout.JAVA_DOUBLE
    private val P = ValueLayout.ADDRESS
    private val blas = SymbolLookup.libraryLookup(
        System.getenv("BLAS_LIB") ?: "/System/Library/Frameworks/Accelerate.framework/Accelerate",
        Arena.global())
    private val mm: MethodHandle = Linker.nativeLinker().downcallHandle(
        blas.find("cblas_dgemm").orElseThrow(),
        FunctionDescriptor.ofVoid(I,I,I,I,I,I,D,P,I,P,I,D,P,I),
        Linker.Option.critical(true))
    fun mul(m: Int, n: Int, k: Int, a: DoubleArray, ta: Boolean, b: DoubleArray, tb: Boolean): DoubleArray {
        require(a.size == m*k && b.size == k*n)
        val c = DoubleArray(m*n)
        mm.invokeExact(101, if (ta) 112 else 111, if (tb) 112 else 111, m,n,k,1.0,
            MemorySegment.ofArray(a), if (ta) m else k,
            MemorySegment.ofArray(b), if (tb) k else n, 0.0, MemorySegment.ofArray(c),n)
        return c
    }
}

// A trainable multiplicative hidden layer with a shared eight-channel readout.
// Contract one axis at a time to avoid materialising all neuron products.
class Network(val branches: List<Branch>, rng: Random) {
    val count = branches.fold(CHANNELS) { n,b -> n*b.width }
    val weights = DoubleArray(count) { rng.nextGaussian()*0.05/sqrt(count.toDouble()/CHANNELS) }
    lateinit var grad: DoubleArray
    private val tape = arrayOfNulls<DoubleArray>(3)
    private val layers = arrayOfNulls<DoubleArray>(3)

    private fun apply(inputs: List<Array<DoubleArray>>, training: Boolean): DoubleArray {
        var h = weights
        for (j in 2 downTo 0) {
            val width = branches[j].width
            val size = inputs[j][0].size
            val z = DoubleArray(width*size)
            for (i in 0 until width) inputs[j][i].copyInto(z,i*size)
            if (training) {
                tape[j] = h
                layers[j] = z
            }
            h = Dense.mul(size,h.size/width,width,z,true,h,true)
        }
        return h
    }
    fun predict() = apply(branches.map { it.forward(); it.activations },true)
    fun infer(axes: List<DoubleArray>, primitive: Boolean=false) = apply(
        branches.mapIndexed { j,b ->
            val y = axes[j].map { b.infer(it,primitive) }
            Array(b.width) { i -> DoubleArray(y.size) { s -> y[s][i] } }
        }, false)

    fun backward(error: DoubleArray) {
        var d = error
        for (j in 0..2) {
            val b = branches[j]
            val h = tape[j]!!
            val rows = h.size/b.width
            val z = layers[j]!!
            val dz = Dense.mul(b.width,b.x.size,rows,h,true,d,true)
            b.backward(Array(b.width) { i -> dz.copyOfRange(i*b.x.size,(i+1)*b.x.size) })
            d = Dense.mul(rows,b.width,b.x.size,d,true,z,true)
        }
        grad = d
    }

    fun angles() = branches.flatMap { it.p.asIterable() }.toDoubleArray()
}
