import java.math.BigDecimal
import java.math.MathContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.log10

// JVM equivalent of research/utils/paths.py. Resolve from the source directory.
fun get_mirror_path(source: Path, target: String): Path {
    val research = source.parent.parent.parent
    val experiments = research.resolve("experiments")
    require(source.startsWith(experiments))
    return Files.createDirectories(research.resolve(target).resolve(experiments.relativize(source)))
}

// NPY v1, little-endian float64, C order. Keep the existing NPZ interchange format.
private fun ZipOutputStream.array(name: String, shape: IntArray, data: DoubleArray) {
    require(shape.reduce(Int::times) == data.size)
    putNextEntry(ZipEntry("$name.npy"))
    val dims = shape.joinToString(", ", "(", if (shape.size == 1) ",)" else ")")
    val dict = "{'descr': '<f8', 'fortran_order': False, 'shape': $dims, }"
    val header = dict + " ".repeat((64 - (11 + dict.length) % 64) % 64) + "\n"
    write(0x93)
    write("NUMPY".toByteArray())
    write(1)
    write(0)
    write(header.length and 255)
    write(header.length ushr 8)
    write(header.toByteArray())
    val buffer = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
    for (value in data) {
        buffer.putDouble(value)
        if (!buffer.hasRemaining()) {
            write(buffer.array())
            buffer.clear()
        }
    }
    write(buffer.array(), 0, buffer.position())
    closeEntry()
}

private fun references(flat: Path): List<BigDecimal> {
    val dir = Files.newDirectoryStream(flat, "*-precision-water-volume").use { it.single() }
    val lines = Files.readAllLines(dir.resolve("integrals.csv"))
    require(lines.size == CHANNELS + 1)
    val header = lines.first().split(',')
    return lines.drop(1).mapIndexed { c, line ->
        val fields = header.zip(line.split(',')).toMap()
        require(fields["integral"] == "I_${c + 1}")
        require(listOf("a", "b", "m", "n").map { fields.getValue(it).toInt() } == parameters(c))
        require(fields.getValue("t_max").toDouble() == T_MAX)
        fields.getValue("reference").toBigDecimal()
    }
}


fun save(out: Path, net: Network, estimates:DoubleArray, errors:DoubleArray) {
    ZipOutputStream(Files.newOutputStream(out.resolve("model.npz"))).use { zip ->
        for ((i,b) in net.branches.withIndex()) {
            zip.array("branch$i", intArrayOf(b.width,3),b.p)
            zip.array("inputs$i", intArrayOf(b.x.size),b.x)
        }
        zip.array("weights", intArrayOf(CHANNELS,*net.branches.map {it.width}.toIntArray()),net.weights)
        zip.array("estimates",intArrayOf(CHANNELS),estimates)
        zip.array("test_l2",intArrayOf(CHANNELS),errors)
    }
}

private fun reload(out: Path): Pair<DoubleArray,DoubleArray> {
    java.util.zip.ZipFile(out.resolve("model.npz").toFile()).use { zip ->
        fun read(name:String):DoubleArray {
            val bytes = zip.getInputStream(zip.getEntry("$name.npy")).use { it.readBytes() }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            buf.position(10 + buf.getShort(8).toInt())
            check(buf.remaining()%8==0)
            return DoubleArray(buf.remaining()/8).also { buf.asDoubleBuffer().get(it) }
        }
        val rng = java.util.Random(1)
        val branches = List(3) { j ->
            val p = read("branch$j")
            Branch(p.size/3,read("inputs$j"),rng).also { p.copyInto(it.p); it.forward() }
        }
        val net = Network(branches,rng)
        read("weights").copyInto(net.weights)
        val estimates = corners(net)
        val saved = read("estimates")
        check(estimates.indices.all { kotlin.math.abs(estimates[it]-saved[it]) < 1e-13 })
        return saved to read("test_l2")
    }
}

// Only the explicit --score command calls this function. Load every model
// and independently repeat the corner readout before opening any reference.
fun score(root: Path,seeds:List<Long>) {
    val runs = seeds.map { reload(root.resolve("seed-$it")) }
    val refs = references(root.parent)
    val summary = mutableListOf("seed,min_digits,mean_digits,max_digits,max_relative_error,under_1e-10")
    for ((idx,seed) in seeds.withIndex()) {
        val (values,defects) = runs[idx]
        val errors = refs.indices.map { c ->
            (BigDecimal(values[c])-refs[c]).abs().divide(refs[c].abs(),MathContext(70))
        }
        val scores = errors.map { -log10(it.toDouble()) }
        val rows = mutableListOf("integral,a,b,m,n,t_max,estimate,reference,relative_error,correct_digits,test_relative_l2")
        for (c in values.indices) {
            rows.add("I_${c+1},${parameters(c).joinToString(",")},$T_MAX,${values[c]},${refs[c]},${errors[c]},${scores[c]},${defects[c]}")
        }
        Files.write(root.resolve("seed-$seed/integrals.csv"),rows)
        summary.add("$seed,${scores.min()},${scores.average()},${scores.max()},${errors.max().toDouble()},${errors.count { it < BigDecimal("1e-10") }}")
        println(summary.last())
    }
    Files.write(root.resolve("summary.csv"),summary)
}
