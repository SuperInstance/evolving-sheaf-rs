use evolving_sheaf::*;

fn spectrum(g: &Graph) -> Spectrum {
    compute_spectrum(g, &SheafConfig::default(), flow_constant, 0.0)
}

#[test]
fn large_cycle_matches_the_formula() {
    let n = 200;
    let got = spectrum(&Graph::cycle(n)).eigenvalues;
    let mut want: Vec<f64> = (0..n)
        .map(|k| 2.0 - 2.0 * (std::f64::consts::TAU * k as f64 / n as f64).cos())
        .collect();
    want.sort_by(f64::total_cmp);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-8, "{g} against {w}");
    }
}

#[test]
fn disconnected_graph_has_no_gap() {
    let g = Graph::new(4, vec![Edge::new(0, 1, 1.0), Edge::new(2, 3, 1.0)]);
    assert_eq!(spectrum(&g).lambda1, 0.0);
}

#[test]
fn unusable_input_is_not_known() {
    for g in [
        Graph::new(2, vec![Edge::new(0, 5, 1.0)]),
        Graph::new(2, vec![Edge::new(0, 1, f64::NAN)]),
        Graph::new(1, vec![]),
        Graph::new(0, vec![]),
    ] {
        assert!(spectrum(&g).lambda1.is_nan(), "{g:?}");
    }
}

#[test]
fn small_constructors_do_not_panic() {
    assert_eq!(Graph::complete(0).n_edges, 0);
    assert_eq!(Graph::path(1).n_edges, 0);
}

#[test]
fn empty_trajectory_has_no_transitions() {
    let t = GapTrajectory {
        points: vec![],
        min_gap: 0.0,
        max_gap: 0.0,
        total_change: 0.0,
        n_transitions: 0,
    };
    assert!(detect_phase_transitions(&t).is_empty());
}

#[test]
fn zero_length_interval_has_zero_rate() {
    let tracker = SpectralGapTracker::new(Graph::cycle(4), SheafConfig::default(), flow_constant);
    assert!(tracker
        .track(1.0, 1.0, 3)
        .points
        .iter()
        .all(|p| p.gap_rate == 0.0));
}

#[test]
fn time_index_out_of_range_is_not_another_row() {
    let m = stability_map(
        &Graph::cycle(4),
        &SheafConfig::default(),
        flow_constant,
        &[0.0, 1.0],
        &[0.0],
    );
    assert!(m.get(0, 1).is_nan());
}

#[test]
fn nan_time_is_not_a_flow_value() {
    assert!(flow_pulse(0, f64::NAN).is_nan());
    assert!(flow_random_walk(0, f64::NAN).is_nan());
    flow_random_walk(usize::MAX, 1e30);
}
