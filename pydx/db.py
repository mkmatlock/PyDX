import sqlite3
import numpy as np
import pandas as pd
from .parsers import decode_gap_fill_status, decode_gap_status, decode_mol_structure, decode_peak_areas, decode_peak_model, decode_peak_ratings, decode_retention_times, decode_spectrum, decode_spectrum_to_xml
from sqlalchemy.ext.automap import automap_base
from sqlalchemy import bindparam, create_engine, inspect, text
from typing import List, Tuple, Union
from collections.abc import Iterable

class PyDX(object):
    
    def __init__(self, path):
        self.path = path
        self.engine = create_engine(f"sqlite:///{self.path}")
        Base = automap_base()
        Base.prepare(autoload_with=self.engine)
    
    
    """The following properties return tables with sample data"""
    @property
    def inputs(self):
        if not hasattr(self, '_workflow_data'):
            self._workflow_data = pd.read_sql_table('WorkflowInputFiles', con=self.engine)
        return self._workflow_data
        
    @property
    def samples(self):
        if not hasattr(self, '_samples_data'):
            self._samples_data = pd.read_sql_table('StudyInformation', con=self.engine)
        return self._samples_data
        
        
    """The following properties access feature data and decode peak data vectors and molecular structures"""
    def _decode_feature_vectors(self, features_df):
        features_df[['Area', 'AreaFlags']] = features_df[['Area']].apply(lambda row: decode_peak_areas(row['Area']), axis=1, result_type='expand')
        features_df[['PeakRating', 'PeakRatingFlags']] = features_df[['PeakRating']].apply(lambda row: decode_peak_ratings(row['PeakRating']), axis=1, result_type='expand')
        features_df['GapFillStatus'] = features_df['GapFillStatus'].apply(decode_gap_fill_status)
        features_df['GapStatus'] = features_df['GapStatus'].apply(decode_gap_status)
        features_df['MolStructure'] = features_df['MolStructure'].apply(decode_mol_structure)
        return features_df
    
    @property
    def align_order(self):
        if not hasattr(self, '_align_order_data'):
            self._align_order_data = self.samples[self.samples.SampleType.isin([0, 2, 3])].SampleIdentifier.values
        return self._align_order_data
    
    @property
    def area(self):
        """Construct a DataFrame containing Area with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_areas'):
            self._areas = pd.DataFrame(self.features.Area.tolist(), index=self.features.index, columns=self.align_order)
        return self._areas
    
    @property
    def area_flags(self):
        """Construct a DataFrame containing AreaFlags with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_area_flags'):
            self._area_flags = pd.DataFrame(self.features.AreaFlags.tolist(), index=self.features.index, columns=self.align_order)
        return self._area_flags
    
    @property
    def peak_rating(self):
        """Construct a DataFrame containing PeakRating with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_peak_ratings'):
            self._peak_ratings = pd.DataFrame(self.features.PeakRating.tolist(), index=self.features.index, columns=self.align_order)
        return self._peak_ratings
    
    @property
    def peak_rating_flags(self):
        """Construct a DataFrame containing PeakRatingFlags with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_peak_rating_flags'):
            self._peak_rating_flags = pd.DataFrame(self.features.PeakRatingFlags.tolist(), index=self.features.index, columns=self.align_order)
        return self._peak_rating_flags
    
    @property
    def gap_fill_status(self):
        """Construct a DataFrame containing GapFillStatus with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_gap_fill_status'):
            gfs = [[-1]*len(self.align_order) if pd.isna(L) else L for L in self.features.GapFillStatus.tolist()]
            self._gap_fill_status = pd.DataFrame(gfs, index=self.features.index, columns=self.align_order).astype(int)
        return self._gap_fill_status
    
    @property
    def gap_status(self):
        """Construct a DataFrame containing GapStatus with appropriate feature and sample ID indexing"""
        if not hasattr(self, '_gap_status'):
            gs = [[-1]*len(self.align_order) if pd.isna(L) else L for L in self.features.GapStatus.tolist()]
            self._gap_status = pd.DataFrame(gs, index=self.features.index, columns=self.align_order).astype(int)
        return self._gap_status
    
    @property
    def features(self):
        if not hasattr(self, '_features_data'):
            self._features_data = pd.read_sql_table('ConsolidatedUnknownCompoundItems', con=self.engine, index_col='ID')
            self._decode_feature_vectors(self._features_data)
        return self._features_data 
        
    def get_feature_by_name(self, name):
        tab = pd.read_sql_query(f"SELECT * FROM ConsolidatedUnknownCompoundItems WHERE Name = '{name}'", con=self.engine)
        self._decode_feature_vectors(tab)
        return tab
    
    def get_features_by_id(self, feature_ids):
        if not isinstance(feature_ids, Iterable):
            feature_ids = [feature_ids]
        df = None
        for batch in self.iterate_features(feature_ids):
            if df is None:
                df = batch
            else:
                df = pd.concat([df, batch], ignore_index=True)
        return df
    
    def iterate_features(self, feature_ids=None, batch_size=1000):
        if feature_ids is None:
            feature_ids = pd.read_sql_query("SELECT ID FROM ConsolidatedUnknownCompoundItems", con=self.engine)['ID'].tolist()
        for i in range(0, len(feature_ids), batch_size):
            batch_ids = feature_ids[i:i+batch_size]
            if len(batch_ids) == 1:
                where_clause = f"ID = {batch_ids[0]}"
            else:
                where_clause = f"ID IN {tuple(batch_ids)}"
            tab = pd.read_sql_query(f"SELECT * FROM ConsolidatedUnknownCompoundItems WHERE {where_clause}", con=self.engine)
            self._decode_feature_vectors(tab)
            yield tab
            
    def count_features(self):
        result = pd.read_sql_query("SELECT COUNT(*) AS count FROM ConsolidatedUnknownCompoundItems", con=self.engine)
        return result['count'].iloc[0]

    @property
    def feature_ids(self):
        if not hasattr(self, '_features_ids'):
            result = pd.read_sql_query("SELECT ID FROM ConsolidatedUnknownCompoundItems", con=self.engine)
            self._features_ids = result['ID'].tolist()
        return self._features_ids

    """The following properties return chromatogram data and retention time correction curves"""
    @property
    def chromatograms(self):
        if not hasattr(self, '_chromatograms_data'):
            self._chromatograms_data = pd.read_sql_table('ChromatogramPeakItems', con=self.engine)
        return self._chromatograms_data

    def get_compound_peaks(self, feature_ids=None):
        """Return peaks linked through best-hit ions and their mass spectra.

        Select all features when feature_ids is None. Return the same columns
        and (FeatureID, FileID) index as _get_compound_peaks_old. A peak linked
        through multiple spectra is returned once per feature. Different peaks
        can share an index pair. PeakModel contains decoded Series or None.
        """
        query = """SELECT L.FeatureID, P.FileID,
                          P.Area, P.Mass, P.ApexRT, P.ApexIntensity,
                          P.LeftRT, P.RightRT, P.FWHM, P.IsotopeNumber,
                          P.PQFFWHM2B, P.PQFJ, P.PQFM, P.PQFZZI,
                          P.IsRefPeak, P.PeakModel
                   FROM (
                       SELECT DISTINCT F.ID AS FeatureID,
                              PS.ChromatogramPeakItemsWorkflowID AS PeakWorkflowID,
                              PS.ChromatogramPeakItemsID AS PeakID
                       FROM ConsolidatedUnknownCompoundItems F
                       JOIN ConsolidatedUnknownCompoundItemsBestHitIonInstanceItems FB
                         ON FB.ConsolidatedUnknownCompoundItemsID = F.ID
                       JOIN BestHitIonInstanceItems B
                         ON B.WorkflowID = FB.BestHitIonInstanceItemsWorkflowID
                        AND B.ID = FB.BestHitIonInstanceItemsID
                       JOIN BestHitIonInstanceItemsMassSpectrumItems BS
                         ON BS.BestHitIonInstanceItemsWorkflowID = B.WorkflowID
                        AND BS.BestHitIonInstanceItemsID = B.ID
                       JOIN MassSpectrumItems S
                         ON S.WorkflowID = BS.MassSpectrumItemsWorkflowID
                        AND S.ID = BS.MassSpectrumItemsID
                       JOIN ChromatogramPeakItemsMassSpectrumItems PS
                         ON PS.MassSpectrumItemsWorkflowID = S.WorkflowID
                        AND PS.MassSpectrumItemsID = S.ID
                """
        params = {}
        if feature_ids is not None:
            query += " WHERE F.ID IN :feature_ids"
            params['feature_ids'] = list(feature_ids)
        query += """ ) L JOIN ChromatogramPeakItems P
                       ON P.WorkflowID = L.PeakWorkflowID AND P.ID = L.PeakID"""
        statement = text(query)
        if feature_ids is not None:
            statement = statement.bindparams(bindparam('feature_ids', expanding=True))
        tab = pd.read_sql_query(statement, con=self.engine, params=params)
        tab['PeakModel'] = tab['PeakModel'].map(
            lambda blob: decode_peak_model(blob) if blob is not None else None
        )
        return tab.set_index(['FeatureID', 'FileID'])

    def get_missing_peaks(self, feature_ids=None):
        """Return gap-fill records indexed by (FeatureID, FileID).

        Select all features when feature_ids is None. Preserve all missing-ion
        fields, renaming RetentionTime, LeftRetentionTime and RightRetentionTime
        to ApexRT, LeftRT and RightRT. Multiple ions can share an index pair;
        FillStatus records how each missing ion was handled.
        """
        query = """SELECT F.ID AS FeatureID, M.*
                   FROM ConsolidatedUnknownCompoundItems F
                   JOIN ConsolidatedUnknownCompoundItemsMissingCompoundIonInstanceItems FM
                     ON FM.ConsolidatedUnknownCompoundItemsID = F.ID
                   JOIN MissingCompoundIonInstanceItems M
                     ON M.WorkflowID = FM.MissingCompoundIonInstanceItemsWorkflowID
                    AND M.ID = FM.MissingCompoundIonInstanceItemsID
                """
        params = {}
        if feature_ids is not None:
            query += " WHERE F.ID IN :feature_ids"
            params['feature_ids'] = list(feature_ids)
        statement = text(query)
        if feature_ids is not None:
            statement = statement.bindparams(bindparam('feature_ids', expanding=True))
        tab = pd.read_sql_query(statement, con=self.engine, params=params)
        return tab.rename(columns={
            'RetentionTime': 'ApexRT',
            'LeftRetentionTime': 'LeftRT',
            'RightRetentionTime': 'RightRT',
        }).set_index(['FeatureID', 'FileID'])

    def sample_names_by_file_id(self, file_ids=None):
        """Map workflow FileIDs to sample identifiers through StudyFileID."""
        samples = self.samples.set_index('StudyFileID', verify_integrity=True).SampleIdentifier
        study_ids = self.inputs.set_index('FileID', verify_integrity=True).StudyFileID
        if file_ids is not None:
            study_ids = study_ids.reindex(list(file_ids))
        names = study_ids.map(samples)
        if names.isna().any():
            raise ValueError(f'Missing sample identifiers for FileIDs {names[names.isna()].index.tolist()}')
        if not names.is_unique:
            raise ValueError('Sample identifiers must be unique across mapped files')
        return names.to_dict()

    def get_peak_integrals(self, feature_ids, file_map, extra_blanks=None, ppm=5.):
        """Integrate reference-ion signal from FileID -> mzML path mappings.

        Return a DataFrame indexed by (FeatureID, SampleIdentifier), with Area in counts
        times seconds, Mass, ApexRT, LeftRT, RightRT, Polarity (1 positive, 2 negative),
        and BoundsSource ('detected', 'missing' or 'imputed'). ApexRT is the
        selected peak time in sample minutes, or the feature retention time
        for imputed blanks. LeftRT and
        RightRT are the integration bounds in each mzML file's own minutes.
        Map aligned bounds from CorrectedRT back to OriginalRT, leaving
        endpoints outside the correction range as NaN. Passing None
        for feature_ids selects all features.
        Detected reference peaks take precedence over missing-ion windows.

        extra_blanks maps sample names to mzML paths. These names appear in
        the SampleIdentifier index level. Blanks use the feature mass and base bounds
        on uncorrected scans, with BoundsSource set to 'imputed'. When the
        feature lacks valid bounds, use the highest-area detected reference
        peak across all files. Without either window, statistics are unavailable.

        The additional mean and variance columns describe XIC intensities at
        measured scans within the inclusive window, including zeros. Variance
        is the population variance (ddof=0); statistics are unweighted by time
        and exclude interpolated boundary values. They are NaN if no measured
        scans fall within the window. N counts the scans used for these
        statistics, including zeros; N is 0 when no statistics are calculated.

        PQFFWHM2B, PQFJ, PQFM and PQFZZI estimate Compound Discoverer's
        width ratio, jaggedness, modality and zig-zag index from the integrated
        XIC, including interpolated endpoints. PeakQuality is a PyDX shape
        score from 0 to 100 (higher is better). Each factor subtracts up to
        25 points, saturating at 1. Quality is NaN for unavailable windows,
        fewer than three points or no peak height above the edge baseline.

        Adjacent Mean, Adjacent Variance and Adjacent N describe measured
        scans from max(0, LeftRT - (RightRT - LeftRT)) through LeftRT,
        inclusive, using the reported sample times. No scans or a zero-width
        window gives NaN for both statistics and a count of zero.

        ppm sets the mass tolerance (default ±5 ppm) for reference peak
        matching and centroid extraction in both peak and adjacent windows.
        Use positive/negative MS1 centroid maxima and trapezoidal
        integration, interpolating intensities at exact RT boundaries. Apply
        the file's RT correction before integrating; use raw RT if no correction
        record exists. Missing-ion records supply windows, never their stored
        areas: absent centroids contribute zero, without filling internal gaps,
        baseline subtraction, simulated peaks or noise replacement. Return NaN
        for unavailable windows or insufficient scan coverage. Load each mapped
        mzML file at most once.
        """
        from .integration import (
            _QUALITY_COLUMNS, _adjacent_statistics, _base_bounds, _integrate_xic,
            _load_ms1, _reference_polarity,
        )
        from tqdm.auto import tqdm

        if not np.isfinite(ppm) or ppm <= 0:
            raise ValueError('ppm must be finite and positive')
        stats = ['Area', 'Mean', 'Variance', 'N', *_QUALITY_COLUMNS,
                 'Adjacent Mean', 'Adjacent Variance', 'Adjacent N']
        columns = ['Area', 'Mass', 'ApexRT', 'LeftRT', 'RightRT', 'Polarity', 'BoundsSource', *stats[1:]]
        feature_ids = list(dict.fromkeys(self.feature_ids if feature_ids is None else feature_ids))
        extra_blanks = extra_blanks or {}
        if file_map.keys() & extra_blanks.keys():
            raise ValueError('Blank sample names must be distinct from mapped FileIDs')
        files = {**file_map, **extra_blanks}
        names = self.sample_names_by_file_id(file_map) if file_map else {}
        if set(names.values()).intersection(extra_blanks):
            raise ValueError('Blank sample names must be distinct from aligned sample identifiers')
        names.update({name: name for name in extra_blanks})
        index = pd.MultiIndex.from_product([feature_ids, list(names.values())],
                                           names=['FeatureID', 'SampleIdentifier'])
        result = pd.DataFrame(index=index, columns=columns)
        result[['N', 'Adjacent N']] = 0
        if result.empty:
            return result
        bounds = ''
        if extra_blanks:
            fields = {col['name'] for col in inspect(self.engine).get_columns('ConsolidatedUnknownCompoundItems')}
            if {'LeftRT', 'RightRT'} <= fields:
                bounds = ', LeftRT, RightRT'
        statement = text(f'''SELECT ID, MassOverCharge, ReferenceIon, RetentionTime{bounds}
                            FROM ConsolidatedUnknownCompoundItems
                            WHERE ID IN :feature_ids''').bindparams(
            bindparam('feature_ids', expanding=True)
        )
        features = pd.read_sql_query(statement, self.engine, params={'feature_ids': feature_ids}).set_index('ID')
        unknown = set(feature_ids) - set(features.index)
        if unknown:
            raise ValueError(f'Unknown feature IDs: {sorted(unknown)}')
        if extra_blanks:
            if not bounds:
                features[['LeftRT', 'RightRT']] = np.nan
            base = features[['LeftRT', 'RightRT']].astype(float)
            valid = np.isfinite(base).all(axis=1) & (base.LeftRT < base.RightRT)
        estimate_bounds = bool(extra_blanks) and not valid.all()
        if file_map or estimate_bounds:
            detected = self.get_compound_peaks(feature_ids).reset_index()
            if not estimate_bounds:
                detected = detected[detected.FileID.isin(file_map)]
            detected_groups = dict(tuple(detected.groupby('FeatureID')))
        if file_map:
            missing = self.get_missing_peaks(feature_ids).reset_index()
            missing = missing[missing.FileID.isin(file_map)]
            missing_groups = dict(tuple(missing.groupby('FeatureID')))
        corrections = self.corrected_retention_times if file_map else None
        windows = {key: [] for key in files}
        for fid, feature in tqdm(features.iterrows(), total=len(features), desc='Peak bounds', unit='feature'):
            polarity = _reference_polarity(feature.ReferenceIon)
            mass = feature.MassOverCharge
            result.loc[fid, 'Polarity'] = polarity
            result.loc[fid, 'Mass'] = mass
            selected = {}
            if file_map or estimate_bounds:
                peaks = detected_groups.get(fid, detected.iloc[:0])
                refs = peaks[(peaks.IsRefPeak == 1) & ((peaks.Mass - mass).abs() <= mass * ppm * 1e-6)]
            if file_map:
                peaks = missing_groups.get(fid, missing.iloc[:0])
                gaps = peaks[(peaks.IonDescription.astype('string').str.strip() == feature.ReferenceIon.strip())
                             & (np.sign(peaks.Charge) == (1 if polarity == 1 else -1))]
                for source, candidates in [('detected', refs), ('missing', gaps)]:
                    for file_id, group in candidates.groupby('FileID'):
                        if file_id not in file_map or file_id in selected:
                            continue
                        peak = group.iloc[(group.ApexRT - feature.RetentionTime).abs().argmin()]
                        selected[file_id] = (peak.Mass, peak.ApexRT, peak.LeftRT, peak.RightRT, source)
            if extra_blanks:
                left, right = base.loc[fid] if valid.at[fid] else _base_bounds(refs)
                for name in extra_blanks:
                    selected[name] = (mass, feature.RetentionTime, left, right, 'imputed')
            for file_id, (mz, apex, left, right, source) in selected.items():
                key = (fid, names[file_id])
                result.loc[key, ['Mass', 'ApexRT', 'LeftRT', 'RightRT', 'BoundsSource']] = [mz, apex, left, right, source]
                if np.isfinite([mz, left, right]).all() and mz > 0 and left < right:
                    windows[file_id].append((key, mz, left, right, apex, polarity))

        for file_id, path in tqdm(files.items(), desc='Loading and integrating', unit='file'):
            if not windows[file_id]:
                continue
            correction = None
            if file_id in file_map:
                rows = corrections[corrections.FileID == file_id]
                if len(rows) > 1:
                    raise ValueError(f'Multiple RT corrections for FileID {file_id}')
                if len(rows):
                    correction = rows.iloc[0]
            raw, aligned = _load_ms1(path, correction)
            times = np.array([w[2:5] for w in windows[file_id]], dtype=float)
            if correction is not None:
                # Determine the width in sample minutes after inverse alignment.
                times = np.interp(
                    times, correction.CorrectedRT, correction.OriginalRT,
                    left=np.nan, right=np.nan,
                )
                keys = [window[0] for window in windows[file_id]]
                result.loc[keys, ['LeftRT', 'RightRT', 'ApexRT']] = times
            for (key, mass, left, right, _, polarity), bounds in zip(windows[file_id], times[:, :2]):
                peak = _integrate_xic(*aligned[polarity], mass, left, right, ppm=ppm)
                adjacent = _adjacent_statistics(*raw[polarity], mass, *bounds, ppm=ppm)
                result.loc[key, stats] = (*peak, *adjacent)
        numeric = ['Area', 'Mass', 'ApexRT', 'LeftRT', 'RightRT', 'Mean', 'Variance',
                   'Adjacent Mean', 'Adjacent Variance', *_QUALITY_COLUMNS]
        result[numeric] = result[numeric].astype(float)
        result['Polarity'] = result['Polarity'].astype(int)
        result[['N', 'Adjacent N']] = result[['N', 'Adjacent N']].astype(int)
        return result

    def _get_compound_peaks_old(self, feature_ids=None):
        """Return chromatogram peaks indexed by (FeatureID, FileID).

        Select all features when feature_ids is None. Each associated peak is
        retained, including different adducts and isotopes, so index pairs can
        repeat. PeakModel contains decoded pandas Series (or None if absent).
        """
        query = """SELECT F.ID AS FeatureID, P.FileID,
                          P.Area, P.Mass, P.ApexRT, P.ApexIntensity,
                          P.LeftRT, P.RightRT, P.FWHM, P.IsotopeNumber,
                          P.PQFFWHM2B, P.PQFJ, P.PQFM, P.PQFZZI,
                          P.IsRefPeak, P.PeakModel
                   FROM ConsolidatedUnknownCompoundItems F
                   JOIN ConsolidatedUnknownCompoundItemsUnknownCompoundInstanceItems FI
                     ON FI.ConsolidatedUnknownCompoundItemsID = F.ID
                   JOIN UnknownCompoundInstanceItems I
                     ON I.WorkflowID = FI.UnknownCompoundInstanceItemsWorkflowID
                    AND I.ID = FI.UnknownCompoundInstanceItemsID
                   JOIN UnknownCompoundInstanceItemsUnknownCompoundIonInstanceItems II
                     ON II.UnknownCompoundInstanceItemsWorkflowID = I.WorkflowID
                    AND II.UnknownCompoundInstanceItemsID = I.ID
                   JOIN UnknownCompoundIonInstanceItemsChromatogramPeakItems IP
                     ON IP.UnknownCompoundIonInstanceItemsWorkflowID = II.UnknownCompoundIonInstanceItemsWorkflowID
                    AND IP.UnknownCompoundIonInstanceItemsID = II.UnknownCompoundIonInstanceItemsID
                   JOIN ChromatogramPeakItems P
                     ON P.WorkflowID = IP.ChromatogramPeakItemsWorkflowID
                    AND P.ID = IP.ChromatogramPeakItemsID
                """
        params = {}
        if feature_ids is not None:
            query += " WHERE F.ID IN :feature_ids"
            params['feature_ids'] = list(feature_ids)
            statement = text(query).bindparams(bindparam('feature_ids', expanding=True))
        else:
            statement = text(query)
        tab = pd.read_sql_query(statement, con=self.engine, params=params)
        tab['PeakModel'] = tab['PeakModel'].map(
            lambda blob: decode_peak_model(blob) if blob is not None else None
        )
        return tab.set_index(['FeatureID', 'FileID'])
    
    @property
    def corrected_retention_times(self):
        if not hasattr(self, '_corrected_retention_times_data'):
            self._corrected_retention_times_data = pd.read_sql_table('FileAlignmentCorrectionItems', con=self.engine)
            self._corrected_retention_times_data['OriginalRT'] = self._corrected_retention_times_data['OriginalRT'].apply(lambda blb: decode_retention_times(blb))
            self._corrected_retention_times_data['CorrectedRT'] = self._corrected_retention_times_data['CorrectedRT'].apply(lambda blb: decode_retention_times(blb))
        return self._corrected_retention_times_data
    
    
    """The following properties return tables that link the features to their best ChemSpider hits"""
    @property
    def chemspider_annotations(self):
        if not hasattr(self, '_chemspider_annotations_data'):
            self._chemspider_annotations_data = pd.read_sql_table('ConsolidatedUnknownCompoundItemsChemSpiderResultItems', con=self.engine)
        return self._chemspider_annotations_data
    
    @property
    def chemspider_hits(self):
        if not hasattr(self, '_chemspider_hits_data'):
            self._chemspider_hits_data = pd.read_sql_table('ChemSpiderResultItems', con=self.engine)
            self._chemspider_hits_data['MolStructure'] = self._chemspider_hits_data['MolStructure'].apply(decode_mol_structure)
        return self._chemspider_hits_data
    
    def get_chemspider_search_results_for_feature(self, feature_ids):
        if len(feature_ids) == 1:
            where_clause = f"J.ConsolidatedUnknownCompoundItemsID = {feature_ids[0]}"
        elif len(feature_ids) > 1:
            where_clause = f"J.ConsolidatedUnknownCompoundItemsID IN {tuple(feature_ids)}"
        else:
            raise ValueError("feature_ids must contain at least one ID")
        join = f"""SELECT J.ConsolidatedUnknownCompoundItemsID AS FeatureID, C.ChemSpiderID AS ChemSpiderID, C.Name AS Name, C.Formula AS Formula, C.MolecularWeight AS MolecularWeight, C.InChi AS InChi, C.InChiKey AS InChiKey, C.MolStructure AS Structure, J.DeltaMassInPPM AS DeltaMass, J.MzLogicScore AS Score, J.CompoundMatchStatus AS Status
                        FROM ConsolidatedUnknownCompoundItemsChemSpiderResultItems J JOIN ChemSpiderResultItems C 
                        ON J.ChemSpiderResultItemsChemSpiderID = C.ChemSpiderID
                        WHERE {where_clause}"""
        tab = pd.read_sql_query(join, con=self.engine)
        tab['Structure'] = tab['Structure'].apply(decode_mol_structure)
        return tab
    
    
    """The following properties return tables that link the features to their best mzCloud hits"""
    @property
    def mzcloud_annotations(self):
        if not hasattr(self, '_mzcloud_annotations_data'):
            self._mzcloud_annotations_data = pd.read_sql_table('ConsolidatedUnknownCompoundItemsMzCloudHitItems', con=self.engine)
        return self._mzcloud_annotations_data    
    
    @property
    def mzcloud_search_result_annotations(self):
        if not hasattr(self, '_mzcloud_search_result_annotations_data'):
            self._mzcloud_search_result_annotations_data = pd.read_sql_table('ConsolidatedUnknownCompoundItemsMzCloudSearchResultItems', con=self.engine)
        return self._mzcloud_search_result_annotations_data
    
    @property
    def mzcloud_search_results(self):
        if not hasattr(self, '_mzcloud_search_results_data'):
            self._mzcloud_search_results_data = pd.read_sql_table('MzCloudSearchResultItems', con=self.engine)
            self._mzcloud_search_results_data['MolStructure'] = self._mzcloud_search_results_data['MolStructure'].apply(decode_mol_structure)
        return self._mzcloud_search_results_data

    @property
    def mzcloud_hits(self):
        if not hasattr(self, '_mzcloud_hits_data'):
            self._mzcloud_hits_data = pd.read_sql_table('MzCloudHitItems', con=self.engine)
            self._mzcloud_hits_data['MolStructure'] = self._mzcloud_hits_data['MolStructure'].apply(decode_mol_structure)
        return self._mzcloud_hits_data
        
    def get_mzcloud_search_results_for_feature(self, feature_ids):
        if len(feature_ids) == 1:
            where_clause = f"J.ConsolidatedUnknownCompoundItemsID = {feature_ids[0]}"
        elif len(feature_ids) > 1:
            where_clause = f"J.ConsolidatedUnknownCompoundItemsID IN {tuple(feature_ids)}"
        else:
            raise ValueError("feature_ids must contain at least one ID")
        join = f"""SELECT J.ConsolidatedUnknownCompoundItemsID AS FeatureID, M.MzCloudId AS MzCloudID, M.KeggId as KeggID, M.Name AS Name, M.Formula AS Formula, M.Mass AS MolecularWeight, M.MolStructure as Structure, J.DeltaMassInPPM AS DeltaMass, J.MzLibraryMatchFactor AS Score, J.Confidence AS Confidence, J.CompoundMatchStatus AS Status
                        FROM ConsolidatedUnknownCompoundItemsMzCloudSearchResultItems J JOIN MzCloudSearchResultItems M 
                        ON J.MzCloudSearchResultItemsID = M.ID
                        WHERE {where_clause}"""
        tab = pd.read_sql_query(join, con=self.engine)
        tab['Structure'] = tab['Structure'].apply(decode_mol_structure)
        return tab
    
    """The following properties return tables that link the features to their best hit ions and associated spectra"""
    @property
    def spectrum_ids(self):
        if not hasattr(self, '_spectrum_ids'):
            result = pd.read_sql_query("SELECT ID FROM MassSpectrumItems", con=self.engine)
            self._spectrum_ids = result['ID'].tolist()
        return self._spectrum_ids
    
    def filter_spectrum_ids(self, msn_level=None, activation_type=None, polarity=None):
        where_clauses = []
        if msn_level is not None:
            where_clauses.append(f"MSOrder = {msn_level}")
        if activation_type is not None:
            where_clauses.append(f"ActivationType = '{activation_type}'")
        if polarity is not None:
            where_clauses.append(f"Polarity = '{polarity}'")
        if len(where_clauses) > 0:
            where_statement = " AND ".join(where_clauses)
            result = pd.read_sql_query(f"SELECT ID FROM MassSpectrumItems WHERE {where_statement}", con=self.engine)
        else:
            result = pd.read_sql_query("SELECT ID FROM MassSpectrumItems", con=self.engine)
        return result['ID'].tolist()
        
    def _decode_spectra(self, spectra_df):
        ndf = spectra_df.apply(lambda row: decode_spectrum(row.Spectrum), axis=1, result_type='expand')
        spectra_df['Metadata'] = ndf[0]
        spectra_df['Precursor'] = ndf[1]
        spectra_df['Spectrum'] = ndf[2]
        
    @property
    def spectra(self):
        if not hasattr(self, '_spectra_data'):
            self._spectra_data = pd.read_sql_table('MassSpectrumItems', con=self.engine)
            self._decode_spectra(self._spectra_data)
        return self._spectra_data
    
    def feature_to_spectra(self, feature_ids=None, spectrum_ids=None):
        where_clauses = []
        if feature_ids is not None:
            where_clauses.append(f"BHI.ConsolidatedUnknownCompoundItemsID IN ({', '.join([str(fid) for fid in feature_ids])})")
        if spectrum_ids is not None:
            where_clauses.append(f"BHIMS.MassSpectrumItemsID IN ({', '.join([str(sid) for sid in spectrum_ids])})")
        if len(where_clauses) == 0:
            where_clause = ""
        else:
            where_clause = "WHERE " + " AND ".join(where_clauses)

        Q = f"""SELECT BHI.ConsolidatedUnknownCompoundItemsID AS FeatureID, BHIMS.MassSpectrumItemsID AS SpectrumID
                FROM ConsolidatedUnknownCompoundItemsBestHitIonInstanceItems BHI 
                    JOIN BestHitIonInstanceItemsMassSpectrumItems BHIMS 
                        ON BHI.BestHitIonInstanceItemsWorkflowID = BHIMS.BestHitIonInstanceItemsWorkflowID 
                            AND BHI.BestHitIonInstanceItemsID = BHIMS.BestHitIonInstanceItemsID
                {where_clause}"""
        tab = pd.read_sql_query(Q, con=self.engine)
        return tab
    
    def get_spectra_by_id(self, spectrum_ids, asxml=False):
        if type(spectrum_ids) == int: 
            spectrum_ids = [spectrum_ids]
        if len(spectrum_ids) == 1:
            where_clause = f"MS.ID = {spectrum_ids[0]}"
        elif len(spectrum_ids) > 1:
            where_clause = f"MS.ID IN ({', '.join([str(sid) for sid in spectrum_ids])})"
        else:
            raise ValueError("spectrum_ids must contain at least one ID")
        
        Q = f"""SELECT MS.WorkflowID AS WorkflowID, MS.ID AS SpectrumID, MS.FileID AS FileID, MS.MSOrder AS MSn, MS.Polarity AS Polarity, MS.RetentionTime AS RetentionTime, MS.ResolutionAtMass200 AS Resolution, MS.ActivationType AS ActivationType, MS.ScanType AS ScanType, MS.Ionization AS Ionization, MS.MassAnalyzer AS MassAnalyzer, MS.Spectrum AS Spectrum
                    FROM MassSpectrumItems MS WHERE {where_clause}"""
        
        tab = pd.read_sql_query(Q, con=self.engine)
        if asxml:
            tab['Spectrum'] = tab['Spectrum'].apply(decode_spectrum_to_xml)
        else:
            self._decode_spectra(tab)
        return tab
    
    @property
    def best_hit_ion_annotations(self):
        if not hasattr(self, '_best_hit_ion_annotations_data'):
            self._best_hit_ion_annotations_data = pd.read_sql_table('ConsolidatedUnknownCompoundItemsBestHitIonInstanceItems', con=self.engine)
        return self._best_hit_ion_annotations_data
    
    @property 
    def best_hit_ions(self):
        if not hasattr(self, '_best_hit_ions_data'):
            self._best_hit_ions_data = pd.read_sql_table('BestHitIonInstanceItems', con=self.engine)
        return self._best_hit_ions_data
    
    @property
    def spectra_ion_annotations(self):
        if not hasattr(self, '_mass_spectra_ion_annotations_data'):
            self._mass_spectra_ion_annotations_data = pd.read_sql_table('BestHitIonInstanceItemsMassSpectrumItems', con=self.engine)
        return self._mass_spectra_ion_annotations_data
    
    def get_compound_spectra(self, feature_ids, asxml=False):
        if len(feature_ids) == 1:
                where_clause = f"BHI.ConsolidatedUnknownCompoundItemsID = {feature_ids[0]}"
        elif len(feature_ids) > 1:
            where_clause = f"BHI.ConsolidatedUnknownCompoundItemsID IN ({', '.join([str(fid) for fid in feature_ids])})"
        else:
            raise ValueError("feature_ids must contain at least one ID")
        Q = f"""SELECT BHI.ConsolidatedUnknownCompoundItemsID AS FeatureID, MS.WorkflowID AS WorkflowID, MS.ID AS SpectrumID, MS.FileID AS FileID, MS.MSOrder AS MSn, MS.Polarity AS Polarity, MS.RetentionTime AS RetentionTime, MS.ResolutionAtMass200 AS Resolution, MS.ActivationType AS ActivationType, MS.ScanType AS ScanType, MS.Ionization AS Ionization, MS.MassAnalyzer AS MassAnalyzer, MS.Spectrum AS Spectrum
                FROM ConsolidatedUnknownCompoundItemsBestHitIonInstanceItems BHI 
                        JOIN BestHitIonInstanceItemsMassSpectrumItems BHIMS 
                            ON BHI.BestHitIonInstanceItemsWorkflowID = BHIMS.BestHitIonInstanceItemsWorkflowID 
                                AND BHI.BestHitIonInstanceItemsID = BHIMS.BestHitIonInstanceItemsID
                        JOIN MassSpectrumItems MS
                            ON BHIMS.MassSpectrumItemsWorkflowID = MS.WorkflowID
                                AND BHIMS.MassSpectrumItemsID = MS.ID
                WHERE {where_clause}"""
        tab = pd.read_sql_query(Q, con=self.engine)
        if asxml:
            tab['Spectrum'] = tab['Spectrum'].apply(decode_spectrum_to_xml)
        else:
            self._decode_spectra(tab)
        return tab
    
    
    """Utility function to print the schema of a table for debugging purposes"""
    def show_table_schema(self, table_name):
        print(f"Table: {table_name}")
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name, schema='main')
        for column in columns:
            print(f"   Column: {column['name']}, Type: {column['type']}")
