//! Instructions an Apple M1 has and this interpreter once refused, against the answers of an ARM model (QEMU 8.2.2, `-cpu max`,
//! the same under `-cpu neoverse-v1`): numbers, infinities, NaNs of both kinds, zeros and the ends of the ranges.

use super::*;

/// (word, V0, V1, V2; then V0 and FPSR.QC afterwards). Every word has Rd = 0, Rn = 1 and Rm = 2.
type Case = (u32, u128, u128, u128, u128, bool);

fn check(cases: &[Case]) {
    for &(w, v0, v1, v2, want, qc) in cases {
        let mut cpu = Cpu::new();
        cpu.set_vq(0, v0);
        cpu.set_vq(1, v1);
        cpu.set_vq(2, v2);
        let r = exec(&mut cpu, w);
        assert_eq!(r, Ok(()), "{w:08x}");
        assert_eq!(cpu.vq(0), want, "{w:08x} of {v0:x} {v1:x} {v2:x}: {:x}, wanted {want:x}", cpu.vq(0));
        assert_eq!(cpu.fpsr >> 27 & 1 != 0, qc, "{w:08x} of {v0:x} {v1:x} {v2:x}: QC");
        assert!(cpu.vq(1) == v1 && cpu.vq(2) == v2 && cpu.v[3..].iter().all(|v| *v == [0, 0]), "{w:08x} changed another register");
    }
}

/// FCADD, FCMLA, and FCMLA by element, of halves, singles and doubles.
#[test]
fn fcadd_and_fcmla() {
    check(&FCADD_AND_FCMLA);
}
const FCADD_AND_FCMLA: [Case; 36] = [
    (0x2e42_e420, 0x4819_c380_3a32_b1f0_479b_4209_3d5a_b211, 0xb537_ca61_bd0a_b8ee_2ea4_2fd4_ca5d_49f0, 0xb534_c8cf_467e_bceb_3430_4600_cae5_3c51, 0x461b_b076_c9d3_4e6a, false),
    (0x2e42_e420, 0x3555_0000_7e11_0400_fc00_0400_fc00_3555, 0xfc00_0001_3555_0400_fc22_3c00_fc00_3c00, 0x8000_3555_8000_8000_8000_4248_7c00_be00, 0xfe22_3c00_fc00_fc00, false),
    (0x2e42_f420, 0xbe00_7e11_4248_be00_4248_7e11_fc00_7bff, 0x7e11_0000_7e11_7bff_c900_7bff_be00_fc00, 0xfc00_0001_c900_be00_0400_0001_3555_3555, 0xc900_7bff_bf55_fc00, false),
    (0x6e42_e420, 0x3555_0001_3555_fc00_3555_8000_be00_8000, 0xfc22_fc00_4248_0000_0001_4248_7e11_0400, 0xfc22_0001_3c00_3c00_c900_0000_3c00_be00, 0xfe22_7e22_4424_bc00_0001_4a92_7e11_bc00, false),
    (0x6e42_f420, 0x0001_7e11_be00_fc00_3c00_c900_fc00_3555, 0x4248_fc00_7bff_4248_3c00_c900_3555_0400, 0x7e11_0400_3555_0001_0400_7bff_7bff_0001, 0x4248_7e11_7bff_42f3_fbff_c900_3555_7bff, false),
    (0x2e82_e420, 0x42dd_48d4_4021_bed4_3e04_45c4_4265_ccaf, 0xc288_106a_3c93_4aa4_402a_535a_bfba_6adf, 0xbe9e_e31a_428c_5fa4_bf80_90c9_3fe5_fec3, 0x408e_a95e_bee7_6858, false),
    (0x2e82_e420, 0xff80_0000_3f80_0000_7fc0_0011_8000_0000, 0x3f80_0000_7f7f_ffff_7fc0_0011_4049_0fdb, 0x0080_0000_bfc0_0000_ff80_0022_7fc0_0011, 0x7fc0_0011_7fc0_0022, false),
    (0x2e82_f420, 0x7f7f_ffff_0000_0000_3f80_0000_0000_0001, 0x7f7f_ffff_3f80_0000_8000_0000_0080_0000, 0x7f80_0000_ff80_0000_ff80_0000, 0x7f80_0000_ff80_0000, false),
    (0x6e82_e420, 0x0080_0000_4049_0fdb_0000_0000_ff80_0000, 0xff80_0022_7fc0_0011_8000_0000_0000_0001, 0x4049_0fdb_4049_0fdb_0000_0001_0000_0001, 0xffc0_0022_7fc0_0011_0000_0001_0000_0000, false),
    (0x6e82_f420, 0xbfc0_0000_0080_0000_7f80_0000_4049_0fdb, 0x7fc0_0011_ff80_0022_0000_0001_0000_0000, 0x4049_0fdb_ff80_0022_0000_0001_0080_0000, 0x7fc0_0022_ffc0_0022_807f_ffff_0000_0001, false),
    (0x6ec2_e420, 0xc02d_fa74_e582_d922_3ffe_97eb_7676_202c, 0x4017_482d_4f4e_ca66_bfab_9cf2_7a01_c679, 0x3ffb_f3d0_4c8d_14de_400d_bfb1_a9a7_9b43, 0x4023_1403_1211_4c04_bffc_d0b7_e05d_2312, false),
    (0x6ec2_e420, 0x7ff0_0000_0000_0000_4009_21fb_5444_2d18, 0xfff0_0000_0000_0000_7ff0_0000_0000_0000, 0x4009_21fb_5444_2d18_7ff0_0000_0000_0000, 0x7ff8_0000_0000_0000_7ff0_0000_0000_0000, false),
    (0x6ec2_f420, 0xfff0_0000_0000_0022_3ff0_0000_0000_0000, 0xfff0_0000_0000_0022_bff8_0000_0000_0000, 0x7fef_ffff_ffff_ffff_bff8_0000_0000_0000, 0xfff8_0000_0000_0022_7fef_ffff_ffff_ffff, false),
    (0x6e42_c420, 0xba0b_4073_b461_36cf_43e9_bf21_423d_b408, 0x4250_ca61_47b0_378d_c116_c489_ba15_3822, 0xbcfd_3fa2_3476_b28c_c95c_4638_ca91_b716, 0x4b94_cd88_b08c_3544_5292_cf7f_c355_b7b1, false),
    (0x6e42_c420, 0x0400_c900_7c00_be00_fc22_8000_be00_0001, 0xfc00_8000_8000_3555_4248_8000_3555_be00, 0xc900_7c00_3c00_3c00_0000_3555_7c00_0400, 0x0400_7e00_7c00_bcab_fe22_8000_fc00_85ff, false),
    (0x6e42_cc20, 0x4248_7bff_fc00_4248_0400_7e11_3555_0001, 0x7e11_7bff_4248_be00_7c00_c900_3555_0001, 0xc900_fc00_4248_0001_7c00_8000_8000_7e11, 0x7e11_7e11_fc00_c6b9_7e00_7e11_7e11_0001, false),
    (0x6e42_d420, 0x3555_7bff_4248_c900_7c00_7c00_7e11_3c00, 0x7e11_be00_7c00_fc22_7bff_3555_c900_be00, 0x3555_fc22_4248_0000_0400_0001_8000_be00, 0x3aaa_7e22_fe22_fe22_7c00_7c00_7e11_bd00, false),
    (0x6e42_dc20, 0x7e11_8000_be00_be00_fc00_4248_c900_fc00, 0x3555_7bff_fc00_fc22_7c00_3c00_0000_fc00, 0x4248_c900_0000_be00_0000_3c00_be00_0000, 0x7e11_3c30_fc00_7e00_fc00_7e00_c900_fc00, false),
    (0x6e82_c420, 0x3c07_230d_3e7d_ce6d_be98_6dcc_c01c_7e5f, 0xc362_01b3_bd25_f940_42a3_6b96_bf16_7084, 0xc2b5_40af_3e04_21f2_3fbb_dcdb_3ce9_7dc5, 0x406b_8d77_3e78_73c5_bf94_816d_c01d_90cc, false),
    (0x6e82_c420, 0x3f80_0000_0000_0000_0080_0000_ff80_0000, 0x0080_0000_7f7f_ffff_7f7f_ffff_7f80_0000, 0x8000_0000_8000_0000_bfc0_0000_0080_0000, 0x3f80_0000_0000_0000_ff80_0000_7fc0_0000, false),
    (0x6e82_cc20, 0xbfc0_0000_7f80_0000_8000_0000_3f80_0000, 0x7f80_0000_ff80_0022_8000_0000_7f7f_ffff, 0x7fc0_0011_8000_0000_ff80_0022, 0x7fc0_0011_7fc0_0000_ffc0_0022_3f80_0000, false),
    (0x6e82_d420, 0xbfc0_0000_0000_0001_0000_0000_0080_0000, 0x0080_0000_4049_0fdb_8000_0000_0080_0000, 0x7fc0_0011_ff80_0000_4049_0fdb_bfc0_0000, 0xffc0_0011_7f80_0000_8149_0fdb_0120_0000, false),
    (0x6e82_dc20, 0x4049_0fdb_4049_0fdb_4049_0fdb_3f80_0000, 0xbfc0_0000_7f7f_ffff_bfc0_0000_0080_0000, 0x0001_0000_0000_7fc0_0011_4049_0fdb, 0x4049_0fdb_4049_0fdb_40fb_53d2_7fc0_0011, false),
    (0x6ec2_c420, 0x4042_d1ec_5363_32f1_3feb_86eb_706b_27de, 0xbfb8_2ea0_4c45_50de_bfd7_7a83_5d7f_5a7a, 0xc001_65db_7c0b_3813_4036_98b9_0861_d1a1, 0x4043_380a_df71_3903_c01d_b7b2_9755_a660, false),
    (0x6ec2_c420, 0x7fef_ffff_ffff_ffff, 0x4009_21fb_5444_2d18, 0x3ff0_0000_0000_0000_4009_21fb_5444_2d18, 0x4009_21fb_5444_2d18_7fef_ffff_ffff_ffff, false),
    (0x6ec2_cc20, 0xfff0_0000_0000_0000, 0xfff0_0000_0000_0000_4009_21fb_5444_2d18, 0x7ff0_0000_0000_0000_7ff8_0000_0000_0011, 0x7ff8_0000_0000_0011_7ff8_0000_0000_0000, false),
    (0x6ec2_d420, 0x7fef_ffff_ffff_ffff_3ff0_0000_0000_0000, 0x7fef_ffff_ffff_ffff_7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff8_0000_0000_0000_fff0_0000_0000_0000, false),
    (0x6ec2_dc20, 0x3f97_b0dd_7511_3b72_bfd3_58d5_a5a4_a3cb, 0xbfff_4d5a_c466_bff3_3fad_2a8d_e22e_fdf3, 0x402a_03a7_8375_29bf_3f8e_2f62_d176_92b0, 0x3faa_9bde_6a26_9aac_c039_bfd0_32f5_705d, false),
    (0x2f42_1020, 0xc588_393e_2c67_3cf5_c646_c4a1_35df_b47c, 0x3c29_b25b_3402_c294_b328_ba0a_b9c6_b136, 0x46bc_37b0_3025_af9e_334c_c02a_3e75_4280, 0xc77e_c715_2ea9_ba7a, false),
    (0x2f42_1020, 0xbe00_fc22_c900_0400_be00_be00_7e11_0001, 0xfc00_8000_fc22_fc22_fc00_7e11_c900_0001, 0x3c00_be00_7c00_0000_be00_7e11_c900_7bff, 0x7e11_7e11_7e11_1bff, false),
    (0x2f62_3020, 0x7c00_7c00_7bff_fc00_4248_3555_3c00_3c00, 0xfc00_0400_fc22_fc00_0000_3555_7bff_7c00, 0x7bff_be00_fc22_3c00_7e11_fc00_fc00, 0x7e11_3555_7e11_fbff, false),
    (0x6f42_1820, 0xfc00_fc22_0001_7e11_be00_3c00_fc00_7e11, 0x0400_be00_7e11_0001_4248_0001_fc22_3c00, 0xfc00_4248_0000_7c00_4248_8000_fc00_7bff, 0xfc00_fe22_0001_7e11_be00_7c00_fc00_7e11, false),
    (0x6f62_7820, 0xfc22_7e11_fc00_0000_fc00_7bff_0000_3555, 0xfc00_7c00_be00_8000_0400_8000_4248_4248, 0xfc22_7e11_fc22_7bff_c900_0000_3555_7c00, 0xfe22_fe22_fe11_fe22_fe11_fe22_fe11_fe22, false),
    (0x6f82_1020, 0xc247_3531_c282_02ef_3c45_eb00_c32d_9977, 0xc0aa_6b85_c16b_00fd_bd93_d82f_c0cd_e7ad, 0xc10d_35d3_c1ee_d44e_c214_b39d_c229_c6e8, 0x43f8_1c42_440b_99e1_436f_37e6_42c7_04c6, false),
    (0x6f82_1020, 0x0080_0000_7fc0_0011_7f7f_ffff_4049_0fdb, 0xbfc0_0000_bfc0_0000_0000_0000_8000_0000, 0xff80_0000_8000_0000_7f7f_ffff_7f80_0000, 0xff80_0000_7fc0_0011_7f7f_ffff_7fc0_0000, false),
    (0x6f82_5820, 0xff80_0022_0000_0001_0080_0000_8000_0000, 0x0080_0000_bfc0_0000_7f7f_ffff_0000_0001, 0x8000_0000_bfc0_0000_0000_0000_0000_0001, 0xffc0_0022_c010_0000_0080_0000_0000_0002, false),
];
