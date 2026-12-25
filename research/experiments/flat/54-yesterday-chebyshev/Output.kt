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
private fun get_mirror_path(source: Path, target: String): Path {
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

fun report(source: Path, profile: Profile, model: DoubleArray, estimates: DoubleArray,
           defects: DoubleArray, elapsed: Double) {
    val root = get_mirror_path(source, "results")
    val out = if (profile.smoke) Files.createDirectories(root.resolve("smoke")) else root
    ZipOutputStream(Files.newOutputStream(out.resolve("model.npz"))).use {
        it.array("coefficients", profile.degrees + CHANNELS, model)
        it.array("estimates", intArrayOf(CHANNELS), estimates)
    }
    val refs = references(root.parent)
    val scores = DoubleArray(CHANNELS)
    Files.newBufferedWriter(out.resolve("integrals.csv")).use { csv ->
        csv.appendLine("integral,a,b,m,n,t_max,estimate,reference,relative_error,correct_digits,validation_relative_l2")
        for (c in estimates.indices) {
            val ref = refs[c]
            val error = (BigDecimal(estimates[c]) - ref).abs().divide(ref.abs(), MathContext(70))
            scores[c] = -log10(error.toDouble())
            check(scores[c].isFinite())
            val id = "I_${c + 1}"
            val params = parameters(c).joinToString(",")
            csv.appendLine("$id,$params,$T_MAX,${estimates[c]},$ref,$error,${scores[c]},${defects[c]}")
            println("$id = ${estimates[c]}  digits=${scores[c]}  residual=${defects[c]}")
        }
    }
    val digits = """{"min":${scores.min()}, "mean":${scores.average()}, "max":${scores.max()}}"""
    println("Relative digits: $digits")
    val metadata = """
        {
          "degrees": ${profile.degrees.contentToString()},
          "sizes": ${profile.sizes.contentToString()},
          "training_sites": ${profile.sites},
          "validation_sites": ${profile.validation},
          "condition_numbers": ${profile.conditions.contentToString()},
          "circuit_evaluations": $calls,
          "elapsed_seconds": $elapsed,
          "digits": $digits
        }
    """.trimIndent()
    Files.writeString(out.resolve("run.json"), metadata + "\n")
}
