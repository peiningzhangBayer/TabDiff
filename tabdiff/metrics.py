from copy import deepcopy
import numpy as np
import torch
import pandas as pd
# Metrics
from eval.mle.mle import get_evaluator
from eval.visualize_density import plot_density
from sdmetrics.reports.single_table import QualityReport, DiagnosticReport
from sdmetrics.single_table import LogisticDetection
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from tqdm import tqdm


class TabMetrics(object):
    def __init__(self, real_data_path, test_data_path, val_data_path, info, device, metric_list) -> None:
        self.real_data_path = real_data_path
        self.test_data_path = test_data_path
        self.val_data_path = val_data_path
        self.info = info
        self.device = device
        self.real_data_size = len(pd.read_csv(real_data_path))
        self.metric_list = metric_list

    def evaluate(self, syn_data):
        metrics, extras = {}, {}
        syn_data_cp = deepcopy(syn_data)
        for metric in self.metric_list:
            func = eval(f"self.evaluate_{metric}")
            print(f"Evaluating {metric}")
            out_metrics, out_extras = func(syn_data_cp)
            metrics.update(out_metrics)
            extras.update(out_extras)
        return metrics, extras
    
    def evaluate_density(self, syn_data):
        real_data = pd.read_csv(self.real_data_path)
        real_data.columns = range(len(real_data.columns))
        syn_data.columns = range(len(syn_data.columns))
        

        info = deepcopy(self.info)
        
        y_only = len(syn_data.columns)==1
        if y_only:
            target_col_idx = info['target_col_idx'][0]
            syn_data = self.complete_y_only_data(syn_data, real_data, target_col_idx)

        metadata = info['metadata']
        metadata['columns'] = {int(key): value for key, value in metadata['columns'].items()} # ensure that keys are all integers?

        new_real_data, new_syn_data, metadata = reorder(real_data, syn_data, info)

        qual_report = QualityReport()
        qual_report.generate(new_real_data, new_syn_data, metadata)

        diag_report = DiagnosticReport()
        diag_report.generate(new_real_data, new_syn_data, metadata)

        quality =  qual_report.get_properties()
        diag = diag_report.get_properties()

        Shape = quality['Score'][0]
        Trend = quality['Score'][1]

        Overall = (Shape + Trend) / 2

        shape_details = qual_report.get_details(property_name='Column Shapes')
        trend_details = qual_report.get_details(property_name='Column Pair Trends')

        if y_only:
            Shape = shape_details['Score'].min()
        out_metrics = {
            "density/Shape": Shape,
            "density/Trend": Trend,
            "density/Overall": Overall,
        }
        out_extras = {
            "shapes": shape_details,
            "trends": trend_details
        }
        return out_metrics, out_extras
    
    def evaluate_mle(self, syn_data):
        train = syn_data.to_numpy()
        test = pd.read_csv(self.test_data_path).to_numpy()
        val = pd.read_csv(self.val_data_path).to_numpy() if self.val_data_path else None
        
        info = deepcopy(self.info)

        task_type = info['task_type']

        evaluator = get_evaluator(task_type)

        if task_type == 'regression':
            best_r2_scores, best_rmse_scores = evaluator(train, test, info, val=val)
            
            overall_scores = {}
            for score_name in ['best_r2_scores', 'best_rmse_scores']:
                overall_scores[score_name] = {}
                
                scores = eval(score_name)
                for method in scores:
                    name = method['name']  
                    method.pop('name')
                    overall_scores[score_name][name] = method 

        else:
            best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = evaluator(train, test, info, val=val)

            overall_scores = {}
            for score_name in ['best_f1_scores', 'best_weighted_scores', 'best_auroc_scores', 'best_acc_scores', 'best_avg_scores']:
                overall_scores[score_name] = {}
                
                scores = eval(score_name)
                for method in scores:
                    name = method['name']  
                    method.pop('name')
                    overall_scores[score_name][name] = method
                    
        mle_score = overall_scores['best_rmse_scores']['XGBRegressor']['RMSE'] if task_type == 'regression' else overall_scores['best_auroc_scores']['XGBClassifier']['roc_auc']
        out_metrics = {
            "mle": mle_score,
        }
        out_extras = {
            "mle": overall_scores,
        }
        return out_metrics, out_extras
    
    def evaluate_c2st(self, syn_data):
        info = deepcopy(self.info)
        real_data = pd.read_csv(self.real_data_path)

        real_data.columns = range(len(real_data.columns))
        syn_data.columns = range(len(syn_data.columns))

        metadata = info['metadata']
        metadata['columns'] = {int(key): value for key, value in metadata['columns'].items()}

        new_real_data, new_syn_data, metadata = reorder(real_data, syn_data, info)

        score = LogisticDetection.compute(
            real_data=new_real_data,
            synthetic_data=new_syn_data,
            metadata=metadata
        )
        
        out_metrics = {
            "c2st": score,
        }
        out_extras = {}
        return out_metrics, out_extras

    def evaluate_ordinal(self, syn_data):
        info = deepcopy(self.info)
        ordinal_col_idx = info.get('ordinal_col_idx', [])
        if not ordinal_col_idx:
            return {
                "ordinal/CDFError": np.nan,
                "ordinal/SpearmanCorrError": np.nan,
                "ordinal/RiskCurveError": np.nan,
                "ordinal/OrdinalC2ST": np.nan,
            }, {}

        real_data = pd.read_csv(self.real_data_path)
        real_data.columns = range(len(real_data.columns))
        syn_data.columns = range(len(syn_data.columns))

        cdf_errors = []
        spearman_errors = []
        risk_curve_errors = []
        detail_rows = []

        real_encoded = self._encode_dataframe_for_rank(real_data, syn_data, ordinal_col_idx)
        syn_encoded = self._encode_dataframe_for_rank(syn_data, real_data, ordinal_col_idx)
        real_corr = real_encoded.corr(method='spearman')
        syn_corr = syn_encoded.corr(method='spearman')

        target_col_idx = info.get('target_col_idx', [])
        target_col_idx = target_col_idx[0] if target_col_idx else None

        for col_idx in ordinal_col_idx:
            if col_idx not in real_data.columns or col_idx not in syn_data.columns:
                continue

            levels = self._ordered_levels(real_data[col_idx], syn_data[col_idx])
            if len(levels) <= 1:
                continue

            cdf_error = self._cdf_error(real_data[col_idx], syn_data[col_idx], levels)
            cdf_errors.append(cdf_error)

            corr_cols = [idx for idx in real_encoded.columns if idx != col_idx]
            real_corrs = real_corr.loc[col_idx, corr_cols].to_numpy(dtype=float)
            syn_corrs = syn_corr.loc[col_idx, corr_cols].to_numpy(dtype=float)
            valid = np.isfinite(real_corrs) & np.isfinite(syn_corrs)
            spearman_error = np.mean(np.abs(real_corrs[valid] - syn_corrs[valid])) if valid.any() else np.nan
            if np.isfinite(spearman_error):
                spearman_errors.append(spearman_error)

            risk_error = np.nan
            if target_col_idx is not None and target_col_idx in real_data.columns and target_col_idx in syn_data.columns:
                risk_error = self._risk_curve_error(
                    real_data[col_idx],
                    syn_data[col_idx],
                    real_data[target_col_idx],
                    syn_data[target_col_idx],
                    levels,
                )
                if np.isfinite(risk_error):
                    risk_curve_errors.append(risk_error)

            detail_rows.append({
                "column": self._column_name(col_idx),
                "column_idx": col_idx,
                "num_levels": len(levels),
                "cdf_error": cdf_error,
                "spearman_corr_error": spearman_error,
                "risk_curve_error": risk_error,
            })

        ordinal_c2st = self._ordinal_c2st(real_data, syn_data, ordinal_col_idx, target_col_idx)

        out_metrics = {
            "ordinal/CDFError": float(np.mean(cdf_errors)) if cdf_errors else np.nan,
            "ordinal/SpearmanCorrError": float(np.mean(spearman_errors)) if spearman_errors else np.nan,
            "ordinal/RiskCurveError": float(np.mean(risk_curve_errors)) if risk_curve_errors else np.nan,
            "ordinal/OrdinalC2ST": ordinal_c2st,
        }
        out_extras = {
            "ordinal": pd.DataFrame(detail_rows),
        }
        return out_metrics, out_extras

    def evaluate_dcr(self, syn_data):
        info = deepcopy(self.info)
        real_data = pd.read_csv(self.real_data_path)
        test_data = pd.read_csv(self.test_data_path)
        
        num_col_idx = info['num_col_idx']
        cat_col_idx = info['cat_col_idx']
        target_col_idx = info['target_col_idx']

        task_type = info['task_type']
        if task_type == 'regression':
            num_col_idx += target_col_idx
        else:
            cat_col_idx += target_col_idx

        num_ranges = []

        real_data.columns = list(np.arange(len(real_data.columns)))
        syn_data.columns = list(np.arange(len(real_data.columns)))
        test_data.columns = list(np.arange(len(real_data.columns)))
        for i in num_col_idx:
            num_ranges.append(real_data[i].max() - real_data[i].min()) 
        
        num_ranges = np.array(num_ranges)


        num_real_data = real_data[num_col_idx]
        cat_real_data = real_data[cat_col_idx]
        num_syn_data = syn_data[num_col_idx]
        cat_syn_data = syn_data[cat_col_idx]
        num_test_data = test_data[num_col_idx]
        cat_test_data = test_data[cat_col_idx]

        num_real_data_np = num_real_data.to_numpy()
        cat_real_data_np = cat_real_data.to_numpy().astype('str')
        num_syn_data_np = num_syn_data.to_numpy()
        cat_syn_data_np = cat_syn_data.to_numpy().astype('str')
        num_test_data_np = num_test_data.to_numpy()
        cat_test_data_np = cat_test_data.to_numpy().astype('str')

        encoder = OneHotEncoder()
        cat_complete_data_np = np.concatenate([cat_real_data_np, cat_test_data_np], axis=0)
        encoder.fit(cat_complete_data_np)
        # encoder.fit(cat_real_data_np)


        cat_real_data_oh = encoder.transform(cat_real_data_np).toarray()
        cat_syn_data_oh = encoder.transform(cat_syn_data_np).toarray()
        cat_test_data_oh = encoder.transform(cat_test_data_np).toarray()

        num_real_data_np = num_real_data_np / num_ranges
        num_syn_data_np = num_syn_data_np / num_ranges
        num_test_data_np = num_test_data_np / num_ranges

        real_data_np = np.concatenate([num_real_data_np, cat_real_data_oh], axis=1)
        syn_data_np = np.concatenate([num_syn_data_np, cat_syn_data_oh], axis=1)
        test_data_np = np.concatenate([num_test_data_np, cat_test_data_oh], axis=1)

        device = self.device

        real_data_th = torch.tensor(real_data_np).to(device)
        syn_data_th = torch.tensor(syn_data_np).to(device)  
        test_data_th = torch.tensor(test_data_np).to(device)

        dcrs_real = []
        dcrs_test = []
        batch_size = 10000 // cat_real_data_oh.shape[1]   # This esitmation should make sure that dcr_real and dcr_test can be fit into 10GB GPU memory

        for i in tqdm(range((syn_data_th.shape[0] // batch_size) + 1)):
            if i != (syn_data_th.shape[0] // batch_size):
                batch_syn_data_th = syn_data_th[i*batch_size: (i+1) * batch_size]
            else:
                batch_syn_data_th = syn_data_th[i*batch_size:]
                
            dcr_real = (batch_syn_data_th[:, None] - real_data_th).abs().sum(dim = 2).min(dim = 1).values
            dcr_test = (batch_syn_data_th[:, None] - test_data_th).abs().sum(dim = 2).min(dim = 1).values
            dcrs_real.append(dcr_real)
            dcrs_test.append(dcr_test)
            
        dcrs_real = torch.cat(dcrs_real)
        dcrs_test = torch.cat(dcrs_test)
        
        score = (dcrs_real < dcrs_test).nonzero().shape[0] / dcrs_real.shape[0]
        
        out_metrics = {
            "dcr": score,
        }
        out_extras = {
            "dcr_real": dcrs_real.cpu().numpy(),
            "dcr_test": dcrs_test.cpu().numpy(),
        }
        return out_metrics, out_extras
        
    
    def plot_density(self, syn_data):
        syn_data_cp = deepcopy(syn_data)
        real_data = pd.read_csv(self.real_data_path)
        info = deepcopy(self.info)
        y_only = len(syn_data_cp.columns)==1
        if y_only:
            target_col_idx = info['target_col_idx'][0]
            target_col_name = info['column_names'][target_col_idx]
            syn_data_cp = self.complete_y_only_data(syn_data_cp, real_data, target_col_name)
        img = plot_density(syn_data_cp, real_data, info)
        return img
    
    def complete_y_only_data(self, syn_data, real_data, target_col_idx):
        syn_target_col = deepcopy(syn_data.iloc[:, 0])
        syn_data = deepcopy(real_data)
        syn_data[target_col_idx] = syn_target_col
        return syn_data

    def _column_name(self, col_idx):
        column_names = self.info.get('column_names')
        if column_names and col_idx < len(column_names):
            return column_names[col_idx]
        return str(col_idx)

    def _value_key(self, value):
        if pd.isna(value):
            return None
        try:
            float_value = float(value)
            if np.isfinite(float_value):
                if abs(float_value - round(float_value)) < 1e-9:
                    return str(int(round(float_value)))
                return f"{float_value:.12g}"
        except (TypeError, ValueError):
            pass
        return str(value)

    def _ordered_levels(self, real_series, syn_series=None):
        values = []
        for series in [real_series, syn_series]:
            if series is None:
                continue
            values.extend([value for value in series.dropna().tolist()])

        keyed_values = {}
        for value in values:
            key = self._value_key(value)
            if key is not None:
                keyed_values[key] = value

        keys = list(keyed_values.keys())
        if not keys:
            return []

        numeric_values = []
        all_numeric = True
        for key in keys:
            try:
                numeric_values.append(float(key))
            except ValueError:
                all_numeric = False
                break
        if all_numeric:
            return [key for _, key in sorted(zip(numeric_values, keys), key=lambda item: item[0])]

        known_orders = [
            ['No', 'Down', 'Steady', 'Up'],
            ['empty', 'Norm', '>200', '>300'],
            ['empty', 'Norm', '>7', '>8'],
        ]
        for order in known_orders:
            if set(keys).issubset(set(order)):
                return [key for key in order if key in keys]

        return sorted(keys)

    def _encode_with_levels(self, series, levels):
        level_to_code = {level: idx for idx, level in enumerate(levels)}
        unknown_code = len(levels)
        encoded = []
        for value in series:
            key = self._value_key(value)
            if key is None:
                encoded.append(np.nan)
            else:
                encoded.append(level_to_code.get(key, unknown_code))
        return np.array(encoded, dtype=float)

    def _encode_general_series(self, series, ref_series=None):
        combined = series if ref_series is None else pd.concat([series, ref_series], axis=0)
        numeric = pd.to_numeric(combined, errors='coerce')
        if numeric.notna().sum() == combined.notna().sum():
            return pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)

        levels = self._ordered_levels(combined)
        return self._encode_with_levels(series, levels)

    def _encode_dataframe_for_rank(self, data, ref_data, ordinal_col_idx):
        encoded_cols = {}
        for col_idx in data.columns:
            if col_idx in ordinal_col_idx:
                levels = self._ordered_levels(data[col_idx], ref_data[col_idx])
                encoded_cols[col_idx] = self._encode_with_levels(data[col_idx], levels)
            else:
                encoded_cols[col_idx] = self._encode_general_series(data[col_idx], ref_data[col_idx])
        return pd.DataFrame(encoded_cols)

    def _cdf_error(self, real_series, syn_series, levels):
        real_codes = self._encode_with_levels(real_series, levels)
        syn_codes = self._encode_with_levels(syn_series, levels)
        bins = np.arange(len(levels) + 2) - 0.5
        real_hist, _ = np.histogram(real_codes[np.isfinite(real_codes)], bins=bins)
        syn_hist, _ = np.histogram(syn_codes[np.isfinite(syn_codes)], bins=bins)
        real_probs = real_hist / max(real_hist.sum(), 1)
        syn_probs = syn_hist / max(syn_hist.sum(), 1)
        real_cdf = np.cumsum(real_probs)
        syn_cdf = np.cumsum(syn_probs)
        if len(real_cdf) > 1:
            real_cdf = real_cdf[:-1]
            syn_cdf = syn_cdf[:-1]
        return float(np.mean(np.abs(real_cdf - syn_cdf)))

    def _risk_curve_error(self, real_ord, syn_ord, real_target, syn_target, levels):
        real_codes = self._encode_with_levels(real_ord, levels)
        syn_codes = self._encode_with_levels(syn_ord, levels)
        real_y = self._encode_general_series(real_target, syn_target)
        syn_y = self._encode_general_series(syn_target, real_target)

        real_global = np.nanmean(real_y)
        syn_global = np.nanmean(syn_y)
        real_curve = []
        syn_curve = []
        weights = []

        for code in range(len(levels)):
            real_mask = real_codes == code
            syn_mask = syn_codes == code
            if not real_mask.any():
                continue
            real_curve.append(np.nanmean(real_y[real_mask]))
            syn_curve.append(np.nanmean(syn_y[syn_mask]) if syn_mask.any() else syn_global)
            weights.append(real_mask.mean())

        if len(real_curve) == 0:
            return np.nan

        real_curve = np.array(real_curve, dtype=float)
        syn_curve = np.array(syn_curve, dtype=float)
        weights = np.array(weights, dtype=float)
        weights = weights / weights.sum()

        target_range = np.nanmax(real_y) - np.nanmin(real_y)
        if not np.isfinite(target_range) or target_range == 0:
            target_range = 1.0
        curve_error = np.sum(weights * np.abs(real_curve - syn_curve)) / target_range

        if len(real_curve) <= 1:
            return float(curve_error)

        real_delta = np.diff(real_curve)
        syn_delta = np.diff(syn_curve)
        valid = np.abs(real_delta) > 1e-12
        if not valid.any():
            return float(curve_error)

        direction_error = np.mean(np.sign(real_delta[valid]) != np.sign(syn_delta[valid]))
        return float(0.5 * curve_error + 0.5 * direction_error)

    def _ordinal_c2st(self, real_data, syn_data, ordinal_col_idx, target_col_idx):
        features = []
        syn_features = []

        for col_idx in ordinal_col_idx:
            levels = self._ordered_levels(real_data[col_idx], syn_data[col_idx])
            if len(levels) <= 1:
                continue

            real_codes = self._encode_with_levels(real_data[col_idx], levels)
            syn_codes = self._encode_with_levels(syn_data[col_idx], levels)
            denom = max(len(levels) - 1, 1)
            features.append(real_codes / denom)
            syn_features.append(syn_codes / denom)

            real_cdf_lookup = []
            for code in range(len(levels)):
                real_cdf_lookup.append(np.mean(real_codes <= code))
            real_cdf_lookup.append(1.0)
            real_cdf_lookup = np.array(real_cdf_lookup, dtype=float)
            features.append(real_cdf_lookup[np.clip(real_codes.astype(int), 0, len(levels))])
            syn_features.append(real_cdf_lookup[np.clip(syn_codes.astype(int), 0, len(levels))])

        if not features:
            return np.nan

        real_x = np.column_stack(features)
        syn_x = np.column_stack(syn_features)

        if target_col_idx is not None and target_col_idx in real_data.columns and target_col_idx in syn_data.columns:
            real_y_value = self._encode_general_series(real_data[target_col_idx], syn_data[target_col_idx])
            syn_y_value = self._encode_general_series(syn_data[target_col_idx], real_data[target_col_idx])
            target_range = np.nanmax(real_y_value) - np.nanmin(real_y_value)
            if not np.isfinite(target_range) or target_range == 0:
                target_range = 1.0
            real_y_value = ((real_y_value - np.nanmin(real_y_value)) / target_range)[:, None]
            syn_y_value = ((syn_y_value - np.nanmin(syn_y_value)) / target_range)[:, None]
            real_x = np.concatenate([real_x, real_y_value, real_x * real_y_value], axis=1)
            syn_x = np.concatenate([syn_x, syn_y_value, syn_x * syn_y_value], axis=1)

        n = min(len(real_x), len(syn_x), 20000)
        rng = np.random.default_rng(0)
        real_idx = rng.choice(len(real_x), size=n, replace=False)
        syn_idx = rng.choice(len(syn_x), size=n, replace=False)

        x = np.concatenate([real_x[real_idx], syn_x[syn_idx]], axis=0)
        y = np.concatenate([np.zeros(n), np.ones(n)], axis=0)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if np.unique(y).size < 2:
            return 0.5

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.3,
            random_state=0,
            stratify=y,
        )
        clf = LogisticRegression(max_iter=1000, solver='liblinear')
        clf.fit(x_train, y_train)
        score = clf.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, score)
        return float(max(auc, 1 - auc))
        

def reorder(real_data, syn_data, info):
    num_col_idx = deepcopy(info['num_col_idx']) # BUG: info will be modified by += in the next few lines
    cat_col_idx = deepcopy(info['cat_col_idx'])
    target_col_idx = deepcopy(info['target_col_idx'])

    task_type = info['task_type']
    if task_type == 'regression':
        num_col_idx += target_col_idx
    else:
        cat_col_idx += target_col_idx

    real_num_data = real_data[num_col_idx]
    real_cat_data = real_data[cat_col_idx]

    new_real_data = pd.concat([real_num_data, real_cat_data], axis=1)
    new_real_data.columns = range(len(new_real_data.columns))

    syn_num_data = syn_data[num_col_idx]
    syn_cat_data = syn_data[cat_col_idx]
    
    new_syn_data = pd.concat([syn_num_data, syn_cat_data], axis=1)
    new_syn_data.columns = range(len(new_syn_data.columns))

    
    metadata = info['metadata']

    columns = metadata['columns']
    metadata['columns'] = {}

    inverse_idx_mapping = info['inverse_idx_mapping']


    for i in range(len(new_real_data.columns)):
        if i < len(num_col_idx):
            metadata['columns'][i] = columns[num_col_idx[i]]
        else:
            metadata['columns'][i] = columns[cat_col_idx[i-len(num_col_idx)]]
    

    return new_real_data, new_syn_data, metadata
