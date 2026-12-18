package bridge;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.util.Locale;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.MultiLabelInstance;

import moa.classifiers.multitarget.BasicMultiLabelLearner;
import moa.core.Example;
import moa.streams.MultiTargetArffFileStream;

public class MOABRRawRunner extends BasicMultiLabelLearner {
    private static final long serialVersionUID = 1L;
    private static final String PREFIX = "multitarget.BasicMultiLabelLearner";

    public static void main(String[] args) throws Exception {
        String spec = args[0].trim(), arff = args[1], out = args[3];
        int L = Integer.parseInt(args[2]);
        if (!spec.startsWith(PREFIX)) {
            throw new IllegalArgumentException("spec must start with " + PREFIX + ": " + spec);
        }
        MultiTargetArffFileStream stream = new MultiTargetArffFileStream(arff, "1-" + L);
        stream.prepareForUse();
        MOABRRawRunner br = new MOABRRawRunner();
        br.getOptions().setViaCLIString(spec.substring(PREFIX.length()).trim());
        br.setModelContext(stream.getHeader());
        br.prepareForUse();
        long t0 = System.nanoTime();
        try (BufferedWriter w = new BufferedWriter(new FileWriter(out))) {
            StringBuilder sb = new StringBuilder();
            while (stream.hasMoreInstances()) {
                Example<Instance> ex = stream.nextInstance();
                MultiLabelInstance inst = (MultiLabelInstance) ex.getData();
                sb.setLength(0);
                for (int j = 0; j < L; j++) {
                    double s = 0.0;
                    if (br.hasStarted) {
                        s = RawVoteScore.of(br.ensemble[j].getVotesForInstance(br.transformInstance(inst, j)));
                    }
                    if (j > 0) sb.append(',');
                    sb.append(String.format(Locale.ROOT, "%.6f", s));
                }
                w.write(sb.toString());
                w.newLine();
                br.trainOnInstance(ex);
            }
        }
        System.err.printf(Locale.ROOT, "done in %.1f s%n", (System.nanoTime() - t0) / 1e9);
    }
}
