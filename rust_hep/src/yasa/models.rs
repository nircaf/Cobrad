//! Embedded YASA 0.5.0 classifiers (exported by `validation/export_yasa_models.py`) and the
//! `SleepStaging._load_model('auto')` selection: name = "clf_eeg" [+ "+eog"] [+ "+emg"].

use super::lgbm::Booster;
use anyhow::{bail, Context, Result};
use once_cell::sync::OnceCell;
use std::io::Read;

pub struct YasaModel {
    pub name: &'static str,
    pub booster: Booster,
    /// `clf.feature_name_` (== booster feature order)
    pub feature_names: Vec<String>,
    /// `clf.classes_`
    pub classes: Vec<String>,
}

struct Asset {
    name: &'static str,
    gz: &'static [u8],
    meta: &'static str,
}

static ASSETS: [Asset; 4] = [
    Asset {
        name: "clf_eeg",
        gz: include_bytes!("../../assets/yasa/clf_eeg.txt.gz"),
        meta: include_str!("../../assets/yasa/clf_eeg.json"),
    },
    Asset {
        name: "clf_eeg+eog",
        gz: include_bytes!("../../assets/yasa/clf_eeg+eog.txt.gz"),
        meta: include_str!("../../assets/yasa/clf_eeg+eog.json"),
    },
    Asset {
        name: "clf_eeg+emg",
        gz: include_bytes!("../../assets/yasa/clf_eeg+emg.txt.gz"),
        meta: include_str!("../../assets/yasa/clf_eeg+emg.json"),
    },
    Asset {
        name: "clf_eeg+eog+emg",
        gz: include_bytes!("../../assets/yasa/clf_eeg+eog+emg.txt.gz"),
        meta: include_str!("../../assets/yasa/clf_eeg+eog+emg.json"),
    },
];

static CACHE: [OnceCell<YasaModel>; 4] = [OnceCell::new(), OnceCell::new(), OnceCell::new(), OnceCell::new()];

fn load(asset: &Asset) -> Result<YasaModel> {
    let mut text = String::new();
    flate2::read::GzDecoder::new(asset.gz).read_to_string(&mut text).context("gunzip model")?;
    let booster = Booster::from_text(&text)?;
    let meta: serde_json::Value = serde_json::from_str(asset.meta)?;
    let feature_names: Vec<String> = meta["feature_name_"]
        .as_array()
        .context("feature_name_")?
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    let classes: Vec<String> =
        meta["classes_"].as_array().context("classes_")?.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect();
    if !meta["best_iteration_"].is_null() {
        bail!("models with best_iteration_ are not supported (prediction would be truncated)");
    }
    if feature_names != booster.feature_names {
        bail!("feature_name_ differs from booster feature names for {}", asset.name);
    }
    if classes.len() != booster.num_class || booster.num_tree_per_iteration != booster.num_class {
        bail!("unexpected class layout for {}", asset.name);
    }
    Ok(YasaModel { name: asset.name, booster, feature_names, classes })
}

/// Model name chosen by `_load_model('auto')` for the given channel types (no metadata).
pub fn model_name(has_eog: bool, has_emg: bool) -> &'static str {
    match (has_eog, has_emg) {
        (false, false) => "clf_eeg",
        (true, false) => "clf_eeg+eog",
        (false, true) => "clf_eeg+emg",
        (true, true) => "clf_eeg+eog+emg",
    }
}

/// Lazily decompress + parse (once per process) the model for these channel types.
pub fn get_model(has_eog: bool, has_emg: bool) -> Result<&'static YasaModel> {
    let name = model_name(has_eog, has_emg);
    let i = ASSETS.iter().position(|a| a.name == name).unwrap();
    CACHE[i].get_or_try_init(|| load(&ASSETS[i]))
}
