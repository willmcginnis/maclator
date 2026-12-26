//! Single instructions whose own translation once gave another answer than the reference interpreter: what an ARM model says
//! (QEMU 8.2.2), against the translator's code. `run` puts the word before an SVC, translates the two and enters the code; it is
//! this module's for a Mac, and another caller can bring its own, which needs of the translator emit.rs alone.

use maclator_core::cpu::Cpu;

/// (word, V0, V1, V2; then V0 and FPSR.QC afterwards). Rd = 0, Rn = 1 and, where there is an Rm, Rm = 2.
type Case = (u32, u128, u128, u128, u128, bool);

fn check(cases: &[Case], run: &dyn Fn(u32, &mut Cpu)) {
    for &(w, v0, v1, v2, want, qc) in cases {
        for old in [0, 1 << 27] {
            let mut cpu = Cpu::new();
            cpu.set_vq(0, v0);
            cpu.set_vq(1, v1);
            cpu.set_vq(2, v2);
            cpu.fpsr = old;
            run(w, &mut cpu);
            assert_eq!(cpu.vq(0), want, "{w:08x} of {v0:x} {v1:x} {v2:x}: {:x}, wanted {want:x}", cpu.vq(0));
            assert_eq!(cpu.fpsr, old | (qc as u64) << 27, "{w:08x} of {v0:x} {v1:x} {v2:x}: FPSR");
        }
    }
}

/// SQADD, UQADD, SQSUB, UQSUB and UQXTN note in FPSR.QC that a lane saturated, one lane alone too, and only then.
pub fn saturation_is_noted(run: &dyn Fn(u32, &mut Cpu)) {
    check(&SATURATION_IS_NOTED, run);
}
const SATURATION_IS_NOTED: [Case; 40] = [
    (0x0e22_0c20, 0, 0x7f05_0505_0505_0505_7f05_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x7f06_0606_0606_0606, true),
    (0x0e22_0c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0606_0606_0606_0606, false),
    (0x2e22_0c20, 0, 0xff05_0505_0505_0505_ff05_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0xff06_0606_0606_0606, true),
    (0x2e22_0c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0606_0606_0606_0606, false),
    (0x0e22_2c20, 0, 0x8005_0505_0505_0505_8005_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x8004_0404_0404_0404, true),
    (0x0e22_2c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0404_0404_0404_0404, false),
    (0x2e22_2c20, 0, 0x0005_0505_0505_0505_0005_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0004_0404_0404_0404, true),
    (0x2e22_2c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0404_0404_0404_0404, false),
    (0x4e22_0c20, 0, 0x7f05_0505_0505_0505_7f05_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x7f06_0606_0606_0606_7f06_0606_0606_0606, true),
    (0x4e22_0c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0606_0606_0606_0606_0606_0606_0606_0606, false),
    (0x6e22_0c20, 0, 0xff05_0505_0505_0505_ff05_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0xff06_0606_0606_0606_ff06_0606_0606_0606, true),
    (0x6e22_0c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0606_0606_0606_0606_0606_0606_0606_0606, false),
    (0x4e22_2c20, 0, 0x8005_0505_0505_0505_8005_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x8004_0404_0404_0404_8004_0404_0404_0404, true),
    (0x4e22_2c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0404_0404_0404_0404_0404_0404_0404_0404, false),
    (0x6e22_2c20, 0, 0x0005_0505_0505_0505_0005_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0004_0404_0404_0404_0004_0404_0404_0404, true),
    (0x6e22_2c20, 0, 0x0505_0505_0505_0505_0505_0505_0505_0505, 0x0101_0101_0101_0101_0101_0101_0101_0101, 0x0404_0404_0404_0404_0404_0404_0404_0404, false),
    (0x2e21_4820, 0x1111_2222_3333_4444_5555_6666_7777_8888, 0x0007_0100_0007_0100_0007_0100_0007_0100, 0, 0x07ff_07ff_07ff_07ff, true),
    (0x2e21_4820, 0, 0x00ff_0007_00ff_0007_00ff_0007_00ff_0007, 0, 0xff07_ff07_ff07_ff07, false),
    (0x6e21_4820, 0x1111_2222_3333_4444_5555_6666_7777_8888, 0x0100_0007_0100_0007_0100_0007_0100_0007, 0, 0xff07_ff07_ff07_ff07_5555_6666_7777_8888, true),
    (0x6e21_4820, 0, 0x00ff_0007_00ff_0007_00ff_0007_00ff_0007, 0, 0xff07_ff07_ff07_ff07_0000_0000_0000_0000, false),
    (0x0e62_0c20, 0, 0x7fff_0005_0005_0005_7fff_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x7fff_0006_0006_0006, true),
    (0x0e62_0c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0006_0006_0006_0006, false),
    (0x2e62_0c20, 0, 0xffff_0005_0005_0005_ffff_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0xffff_0006_0006_0006, true),
    (0x2e62_0c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0006_0006_0006_0006, false),
    (0x0e62_2c20, 0, 0x8000_0005_0005_0005_8000_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x8000_0004_0004_0004, true),
    (0x0e62_2c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004_0004, false),
    (0x2e62_2c20, 0, 0x0005_0005_0005_0000_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004, true),
    (0x2e62_2c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004_0004, false),
    (0x4e62_0c20, 0, 0x7fff_0005_0005_0005_7fff_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x7fff_0006_0006_0006_7fff_0006_0006_0006, true),
    (0x4e62_0c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0006_0006_0006_0006_0006_0006_0006_0006, false),
    (0x6e62_0c20, 0, 0xffff_0005_0005_0005_ffff_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0xffff_0006_0006_0006_ffff_0006_0006_0006, true),
    (0x6e62_0c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0006_0006_0006_0006_0006_0006_0006_0006, false),
    (0x4e62_2c20, 0, 0x8000_0005_0005_0005_8000_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x8000_0004_0004_0004_8000_0004_0004_0004, true),
    (0x4e62_2c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004_0004_0004_0004_0004_0004, false),
    (0x6e62_2c20, 0, 0x0005_0005_0005_0000_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004_0000_0004_0004_0004, true),
    (0x6e62_2c20, 0, 0x0005_0005_0005_0005_0005_0005_0005_0005, 0x0001_0001_0001_0001_0001_0001_0001_0001, 0x0004_0004_0004_0004_0004_0004_0004_0004, false),
    (0x2e61_4820, 0x1111_2222_3333_4444_5555_6666_7777_8888, 0x0007_0001_0000_0000_0007_0001_0000, 0, 0x0007_ffff_0007_ffff, true),
    (0x2e61_4820, 0, 0xffff_0000_0007_0000_ffff_0000_0007, 0, 0xffff_0007_ffff_0007, false),
    (0x6e61_4820, 0x1111_2222_3333_4444_5555_6666_7777_8888, 0x0001_0000_0000_0007_0001_0000_0000_0007, 0, 0xffff_0007_ffff_0007_5555_6666_7777_8888, true),
    (0x6e61_4820, 0, 0xffff_0000_0007_0000_ffff_0000_0007, 0, 0xffff_0007_ffff_0007_0000_0000_0000_0000, false),
];

/// FADD, FSUB, FMUL, FDIV: a signalling NaN goes before a quiet one, the first of two of a kind before the second, a
/// new NaN has no sign.
pub fn the_right_nan_is_handed_on(run: &dyn Fn(u32, &mut Cpu)) {
    check(&THE_RIGHT_NAN_IS_HANDED_ON, run);
}
const THE_RIGHT_NAN_IS_HANDED_ON: [Case; 56] = [
    (0x1e22_0820, 0, 0x7fc0_0011, 0xff80_0022, 0xffc0_0022, false),
    (0x1e22_0820, 0, 0x7fc0_0011, 0xffc0_0033, 0x7fc0_0011, false),
    (0x1e22_0820, 0, 0, 0x7f80_0000, 0x7fc0_0000, false),
    (0x1e22_0820, 0, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000, false),
    (0x1e22_1820, 0, 0x7fc0_0011, 0xff80_0022, 0xffc0_0022, false),
    (0x1e22_1820, 0, 0x7fc0_0011, 0xffc0_0033, 0x7fc0_0011, false),
    (0x1e22_1820, 0, 0, 0, 0x7fc0_0000, false),
    (0x1e22_1820, 0, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000, false),
    (0x1e22_2820, 0, 0x7fc0_0011, 0xff80_0022, 0xffc0_0022, false),
    (0x1e22_2820, 0, 0x7fc0_0011, 0xffc0_0033, 0x7fc0_0011, false),
    (0x1e22_2820, 0, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, false),
    (0x1e22_2820, 0, 0x3f80_0000, 0x3f80_0000, 0x4000_0000, false),
    (0x1e22_3820, 0, 0x7fc0_0011, 0xff80_0022, 0xffc0_0022, false),
    (0x1e22_3820, 0, 0x7fc0_0011, 0xffc0_0033, 0x7fc0_0011, false),
    (0x1e22_3820, 0, 0x7f80_0000, 0x7f80_0000, 0x7fc0_0000, false),
    (0x1e22_3820, 0, 0x3f80_0000, 0x3f80_0000, 0, false),
    (0x0e22_d420, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0xffc0_0022_4000_0000, false),
    (0x0e22_d420, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, 0x4000_0000_4000_0000, false),
    (0x4e22_d420, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0x7f80_0000_7fc0_0011_ffc0_0022_4000_0000, false),
    (0x4e22_d420, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x4000_0000_4000_0000_4000_0000_4000_0000, false),
    (0x0ea2_d420, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0xffc0_0022_0000_0000, false),
    (0x0ea2_d420, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, 0, false),
    (0x4ea2_d420, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0x7f80_0000_7fc0_0011_ffc0_0022_0000_0000, false),
    (0x4ea2_d420, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0, false),
    (0x2e22_dc20, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0xffc0_0022_3f80_0000, false),
    (0x2e22_dc20, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, false),
    (0x6e22_dc20, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0x7f80_0000_7fc0_0011_ffc0_0022_3f80_0000, false),
    (0x6e22_dc20, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, false),
    (0x2e22_fc20, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0xffc0_0022_3f80_0000, false),
    (0x2e22_fc20, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000, false),
    (0x6e22_fc20, 0, 0x7f80_0000_7fc0_0011_7fc0_0011_3f80_0000, 0x3f80_0000_ffc0_0033_ff80_0022_3f80_0000, 0x7f80_0000_7fc0_0011_ffc0_0022_3f80_0000, false),
    (0x6e22_fc20, 0, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000_3f80_0000_3f80_0000, false),
    (0x1e62_0820, 0, 0x7ff8_0000_0000_0011, 0xfff0_0000_0000_0022, 0xfff8_0000_0000_0022, false),
    (0x1e62_0820, 0, 0x7ff8_0000_0000_0011, 0xfff8_0000_0000_0033, 0x7ff8_0000_0000_0011, false),
    (0x1e62_0820, 0, 0, 0x7ff0_0000_0000_0000, 0x7ff8_0000_0000_0000, false),
    (0x1e62_0820, 0, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, false),
    (0x1e62_1820, 0, 0x7ff8_0000_0000_0011, 0xfff0_0000_0000_0022, 0xfff8_0000_0000_0022, false),
    (0x1e62_1820, 0, 0x7ff8_0000_0000_0011, 0xfff8_0000_0000_0033, 0x7ff8_0000_0000_0011, false),
    (0x1e62_1820, 0, 0, 0, 0x7ff8_0000_0000_0000, false),
    (0x1e62_1820, 0, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, false),
    (0x1e62_2820, 0, 0x7ff8_0000_0000_0011, 0xfff0_0000_0000_0022, 0xfff8_0000_0000_0022, false),
    (0x1e62_2820, 0, 0x7ff8_0000_0000_0011, 0xfff8_0000_0000_0033, 0x7ff8_0000_0000_0011, false),
    (0x1e62_2820, 0, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0000, false),
    (0x1e62_2820, 0, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000, false),
    (0x1e62_3820, 0, 0x7ff8_0000_0000_0011, 0xfff0_0000_0000_0022, 0xfff8_0000_0000_0022, false),
    (0x1e62_3820, 0, 0x7ff8_0000_0000_0011, 0xfff8_0000_0000_0033, 0x7ff8_0000_0000_0011, false),
    (0x1e62_3820, 0, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff8_0000_0000_0000, false),
    (0x1e62_3820, 0, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0, false),
    (0x4e62_d420, 0, 0x7ff8_0000_0000_0011_3ff0_0000_0000_0000, 0xfff0_0000_0000_0022_3ff0_0000_0000_0000, 0xfff8_0000_0000_0022_4000_0000_0000_0000, false),
    (0x4e62_d420, 0, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x4000_0000_0000_0000_4000_0000_0000_0000, false),
    (0x4ee2_d420, 0, 0x7ff8_0000_0000_0011_3ff0_0000_0000_0000, 0xfff0_0000_0000_0022_3ff0_0000_0000_0000, 0xfff8_0000_0000_0022_0000_0000_0000_0000, false),
    (0x4ee2_d420, 0, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0, false),
    (0x6e62_dc20, 0, 0x7ff8_0000_0000_0011_3ff0_0000_0000_0000, 0xfff0_0000_0000_0022_3ff0_0000_0000_0000, 0xfff8_0000_0000_0022_3ff0_0000_0000_0000, false),
    (0x6e62_dc20, 0, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, false),
    (0x6e62_fc20, 0, 0x7ff8_0000_0000_0011_3ff0_0000_0000_0000, 0xfff0_0000_0000_0022_3ff0_0000_0000_0000, 0xfff8_0000_0000_0022_3ff0_0000_0000_0000, false),
    (0x6e62_fc20, 0, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000_3ff0_0000_0000_0000, false),
];

/// XPACI and XPACD of X0: the signature's bits become copies of bit 55, so they are set in an address of the kernel's half.
/// These answers are an M1's under macOS 27.3.1: XPACD keeps the top byte of a user address and fills the kernel's.
pub fn a_kernel_address_loses_its_signature(run: &dyn Fn(u32, &mut Cpu)) {
    for (w, x, want) in [
        (0xdac1_43e0, 0x5a2a_7abc_1234_5678u64, 0x0000_7abc_1234_5678u64), // XPACI
        (0xdac1_43e0, 0xa5d5_fabc_1234_5678, 0xffff_fabc_1234_5678),
        (0xdac1_43e0, 0xffaa_f000_7abc_1234, 0xffff_f000_7abc_1234),
        (0xdac1_47e0, 0x5a2a_7abc_1234_5678, 0x5a00_7abc_1234_5678), // XPACD
        (0xdac1_47e0, 0xa5d5_fabc_1234_5678, 0xffff_fabc_1234_5678),
        (0xdac1_47e0, 0xffaa_f000_7abc_1234, 0xffff_f000_7abc_1234),
    ] {
        let mut cpu = Cpu::new();
        cpu.x[0] = x;
        assert_eq!(maclator_core::interp::exec(&mut cpu, w), Ok(()));
        assert_eq!(cpu.x[0], want, "{w:08x} of {x:x}, the reference");
        cpu.x[0] = x;
        run(w, &mut cpu);
        assert_eq!(cpu.x[0], want, "{w:08x} of {x:x}");
    }
}

/// A loop with one of these instructions keeps its general registers cached: loop_plan takes the reference's calls in
/// their code into account. The control is an instruction that always goes to the reference.
pub fn arithmetic_loops_keep_their_registers() {
    use crate::jit::emit::{emit_block, StubKind, Unit};
    let cached = |w: u32| {
        const PC: u64 = 0x1_0000;
        let code = [w, 0xf100_0529, 0x54ff_ffc1]; // SUBS X9, X9, #1; B.NE to the start
        let mut u = Unit::new(StubKind::Plain, false);
        let l = u.a.create_label();
        u.labels.insert(PC, l);
        emit_block(&mut u, PC, &|a| code.get((a.wrapping_sub(PC) / 4) as usize).copied());
        u.rc_fixed
    };
    for w in [
        0x1e22_0820, 0x1e22_1820, 0x1e22_2820, 0x1e22_3820, 0x1e62_1820, 0x1e62_2820, // FMUL, FDIV, FADD, FSUB S0, S1, S2; FDIV, FADD D
        0x0e22_d420, 0x4e22_d420, 0x4e62_d420, 0x4ea2_d420, 0x6e22_dc20, 0x6e62_fc20, // FADD .2S .4S .2D, FSUB .4S, FMUL .4S, FDIV .2D
        0x6e22_0c20, 0x2e21_4820, 0xdac1_43e0, // UQADD .16B, UQXTN .8B, XPACI X0
    ] {
        assert!(cached(w), "a loop with {w:08x} keeps no register");
    }
    assert!(!cached(0x6e82_e420), "control: FCADD goes to the reference every time");
}

#[cfg(test)]
mod on_a_mac {
    /// In a fresh copy of this test binary: with the code cache mapped, every later fork of the test process is slow (see
    /// `committed_tests`), and a plain fork would copy a lock another test's thread holds just then.
    fn in_a_copy(name: &str, check: fn(&dyn Fn(u32, &mut super::Cpu))) {
        const CHILD: &str = "MCL_ONE_WORD_TEST";
        if std::env::var_os(CHILD).is_none() {
            let name = format!("jit::one_word_tests::on_a_mac::{name}");
            let mut c = std::process::Command::new(std::env::current_exe().unwrap())
                .args([name.as_str(), "--exact", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .spawn()
                .expect("a copy of the test binary starts");
            for _ in 0..1200 {
                if let Some(st) = c.try_wait().unwrap() {
                    assert!(st.success(), "{name} in its copy: {st}");
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let _ = c.kill();
            let _ = c.wait();
            panic!("{name}: its copy was still running after 60 s (killed)");
        }
        check(&|w, cpu| {
            let page = unsafe {
                libc::mmap(std::ptr::null_mut(), 0x1000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0)
            };
            assert!(page != libc::MAP_FAILED, "no guest page");
            unsafe { (page as *mut [u32; 2]).write([w, 0xd400_1001]) }; // then SVC #0x80
            cpu.pc = page as u64;
            let host = crate::jit::translate_for_tests(page as u64).expect("the block is translated");
            crate::jit::enter_for_tests(cpu, host);
            assert_eq!(cpu.exit_reason, crate::jit::emit::EXIT_SVC, "{w:08x} did not reach the SVC");
        });
        println!("one-word test ran in its copy");
    }

    #[test]
    fn arithmetic_loops_keep_their_registers() {
        super::arithmetic_loops_keep_their_registers();
    }

    #[test]
    fn saturation_is_noted() {
        in_a_copy("saturation_is_noted", super::saturation_is_noted);
    }

    #[test]
    fn the_right_nan_is_handed_on() {
        in_a_copy("the_right_nan_is_handed_on", super::the_right_nan_is_handed_on);
    }

    #[test]
    fn a_kernel_address_loses_its_signature() {
        in_a_copy("a_kernel_address_loses_its_signature", super::a_kernel_address_loses_its_signature);
    }
}
