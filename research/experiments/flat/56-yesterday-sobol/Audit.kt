import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.util.zip.ZipFile

// Reload the saved model without access to any reference integral.
fun main(args: Array<String>) {
    val root = get_mirror_path(Path.of(args.single()).toRealPath(), "results")
    val net = QuantumPrimitive(96, CHANNELS, 42L)
    val initial = net.p.copyOf()
    val scales = DoubleArray(CHANNELS)
    ZipFile(root.resolve("model.npz").toFile()).use { zip ->
        fun load(name: String, values: DoubleArray) {
            val bytes = zip.getInputStream(zip.getEntry("$name.npy")).use { it.readBytes() }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            buf.position(10 + buf.getShort(8).toInt())
            require(buf.remaining() == values.size * 8)
            buf.asDoubleBuffer().get(values)
        }
        load("parameters", net.p)
        load("scales", scales)
    }
    val trained = defects(net, scales, 16384, 9876)
    val groups = listOf("angle" to 0..2, "centre" to 3..5, "log_rate" to 6..8,
                        "output_weight" to (9 until net.stride))
    val checks = groups.map { (name, offsets) ->
        val indices = net.p.indices.filter { it % net.stride in offsets }
        val changed = indices.count { kotlin.math.abs(net.p[it] - initial[it]) > 1e-8 }
        val distance = kotlin.math.sqrt(indices.sumOf {
            val d = net.p[it] - initial[it]
            d*d
        })
        println("$name: $changed of ${indices.size} changed")
        "$name,${indices.size},$changed,$distance"
    }
    Files.write(root.resolve("parameter-audit.csv"),
        listOf("group,count,changed_above_1e-8,l2_displacement") + checks)
    for (i in net.p.indices) if (i % net.stride < 3) net.p[i] = initial[i]
    val reset = defects(net, scales, 16384, 9876)
    val rows = listOf("integral,trained_relative_l2,reset_angles_relative_l2") +
        trained.indices.map { "I_${it+1},${trained[it]},${reset[it]}" }
    Files.write(root.resolve("angle-audit.csv"), rows)
    println("Mean test relative L2: trained=${trained.average()} reset=${reset.average()}")
}
