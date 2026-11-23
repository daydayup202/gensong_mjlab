"""Fine-tune v20 with more sustained lateral disturbances."""
import train_unified_robust_v18 as training

make_base_config = training.make_v18_cfg


def make_lateral_config():
    config = make_base_config()
    config.env.events['calibrated_disturbance'].params.update(
        lateral_focus_prob=0.65,
        lat_force_range=(80.0, 230.0),
        lat_dur_range=(0.22, 0.42),
        ramp_iters=400,
    )
    return config


if __name__ == '__main__':
    training.make_v18_cfg = make_lateral_config
    training.main()
