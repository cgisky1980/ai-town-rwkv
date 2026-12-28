//! 程序里的 Windows 资源：清单（app.manifest）、版本信息，打包时再加上图标。用 mingw 的 windres
//! 编成目标文件链进去；本机 MSVC 工具链没有 windres，改用 Windows SDK 的 rc.exe。图标由
//! scripts/windows/build.mjs 画好，经 AI_TOWN_WINDOWS_ICON 传进来。
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rerun-if-env-changed=AI_TOWN_WINDOWS_ICON");
    println!("cargo:rerun-if-env-changed=AI_TOWN_VERSION");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let here = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let version = env::var("AI_TOWN_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").into());
    let mut numbers: Vec<u16> = version
        .split(['.', '-', '+'])
        .filter_map(|part| part.parse().ok())
        .take(4)
        .collect();
    numbers.resize(4, 0);
    let numbers = numbers
        .iter()
        .map(u16::to_string)
        .collect::<Vec<_>>()
        .join(",");
    // windres 认 / 分隔的路径；资源文件按 UTF-8 读，中文写进版本信息
    let path = |p: PathBuf| p.display().to_string().replace('\\', "/");
    let mut rc = String::from("#pragma code_page(65001)\n");
    if let Ok(icon) = env::var("AI_TOWN_WINDOWS_ICON") {
        println!("cargo:rerun-if-changed={icon}");
        rc += &format!("1 ICON \"{}\"\n", path(icon.into()));
    }
    rc += &format!("1 24 \"{}\"\n", path(here.join("app.manifest")));
    rc += &format!(
        r#"1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
FILEOS 0x40004
FILETYPE 0x1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "080404B0"
    BEGIN
      VALUE "FileDescription", "AI小镇"
      VALUE "ProductName", "AI小镇"
      VALUE "FileVersion", "{version}"
      VALUE "ProductVersion", "{version}"
      VALUE "OriginalFilename", "AI小镇.exe"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0804, 1200
  END
END
"#
    );
    let rc_file = out.join("app.rc");
    fs::write(&rc_file, rc).unwrap();
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        let res = out.join("app.res");
        let compiler = env::var("RC")
            .map(PathBuf::from)
            .ok()
            .or_else(find_rc)
            .unwrap_or_else(|| PathBuf::from("rc.exe"));
        let status = Command::new(&compiler)
            .args(["/nologo", "/c", "65001"])
            .arg("/fo")
            .arg(&res)
            .arg(&rc_file)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "运行 {} 失败（需要 Windows SDK 的 rc.exe）：{e}",
                    compiler.display()
                )
            });
        assert!(status.success(), "{} 没能编译资源", compiler.display());
        println!("cargo:rustc-link-arg-bins={}", res.display());
        return;
    }
    let windres = env::var("WINDRES").unwrap_or_else(|_| "x86_64-w64-mingw32-windres".into());
    let object = out.join("app-resources.o");
    let status = Command::new(&windres)
        .args(["-c", "65001", "-O", "coff", "-i"])
        .arg(&rc_file)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|e| panic!("运行 {windres} 失败（要先 brew install mingw-w64）：{e}"));
    assert!(status.success(), "{windres} 没能编译资源");
    println!("cargo:rustc-link-arg-bins={}", object.display());
}

/// 本机 Windows SDK 里的 rc.exe：优先用环境变量指明的版本，否则找已装的最新版本
fn find_rc() -> Option<PathBuf> {
    if let (Ok(dir), Ok(version)) = (env::var("WindowsSdkDir"), env::var("WindowsSDKVersion")) {
        let candidate = PathBuf::from(dir)
            .join("bin")
            .join(version.trim_end_matches('\\'))
            .join("x64/rc.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let kits = PathBuf::from(env::var("ProgramFiles(x86)").ok()?).join("Windows Kits/10/bin");
    let mut versions: Vec<PathBuf> = fs::read_dir(kits)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    versions.sort();
    for version in versions.into_iter().rev() {
        for arch in ["x64", "x86", "arm64"] {
            let candidate = version.join(arch).join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
