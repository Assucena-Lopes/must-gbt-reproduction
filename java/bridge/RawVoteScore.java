package bridge;

public final class RawVoteScore {
    private RawVoteScore() {
    }

    public static double of(double[] v) {
        if (v == null || v.length < 2) {
            return 0.0;
        }
        double a = v[0], b = v[1];
        if (Double.isNaN(a) || Double.isNaN(b)) {
            return 0.0;
        }
        if (Double.isInfinite(b)) {
            return Double.isInfinite(a) ? 0.5 : 1.0;
        }
        if (Double.isInfinite(a)) {
            return 0.0;
        }
        double t = a + b;
        return t > 0 ? b / t : 0.0;
    }
}
