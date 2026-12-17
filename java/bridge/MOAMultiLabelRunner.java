package bridge;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.util.Locale;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.MultiLabelInstance;
import com.yahoo.labs.samoa.instances.Prediction;

import moa.classifiers.MultiLabelLearner;
import moa.core.Example;
import moa.options.ClassOption;
import moa.streams.MultiTargetArffFileStream;

public class MOAMultiLabelRunner {
    public static void main(String[] args) throws Exception {
        String spec = args[0], arff = args[1], out = args[3];
        int L = Integer.parseInt(args[2]);
        MultiTargetArffFileStream stream = new MultiTargetArffFileStream(arff, "1-" + L);
        stream.prepareForUse();
        MultiLabelLearner learner =
                (MultiLabelLearner) ClassOption.cliStringToObject(spec, MultiLabelLearner.class, null);
        learner.setModelContext(stream.getHeader());
        learner.prepareForUse();
        long t0 = System.nanoTime();
        try (BufferedWriter w = new BufferedWriter(new FileWriter(out))) {
            StringBuilder sb = new StringBuilder();
            while (stream.hasMoreInstances()) {
                Example<Instance> ex = stream.nextInstance();
                MultiLabelInstance inst = (MultiLabelInstance) ex.getData();
                Prediction p = learner.getPredictionForInstance(ex);
                sb.setLength(0);
                for (int j = 0; j < L; j++) {
                    double s = 0.0;
                    if (p != null && j < p.numOutputAttributes()) {
                        double[] v = p.getVotes(j);
                        if (v != null && v.length >= 2) {
                            double tot = v[0] + v[1];
                            s = tot > 0 ? v[1] / tot : 0.0;
                        } else if (v != null && v.length == 1) {
                            s = Math.max(0.0, Math.min(1.0, v[0]));
                        }
                    }
                    if (j > 0) sb.append(',');
                    sb.append(String.format(Locale.ROOT, "%.6f", s));
                }
                w.write(sb.toString());
                w.newLine();
                learner.trainOnInstance(ex);
            }
        }
        System.err.printf(Locale.ROOT, "done in %.1f s%n", (System.nanoTime() - t0) / 1e9);
    }
}
