/* Demo UI: React + Ant Design using htm (no build step required), bilingual VI / EN. */
(function () {
    'use strict';
    const { useState, useEffect, useRef, useMemo } = React;
    const { ConfigProvider, theme, Card, Button, Segmented, Select, Slider, InputNumber,
        Tag, Table, Alert, Spin, Upload } = antd;
    const html = htm.bind(React.createElement);

    const DEFAULT_THRESHOLD = 0.3;
    const THEME_KEY = 'styleid-theme';
    const LANG_KEY = 'styleid-lang';

    const I18N = {
        vi: {
            pageTitle: 'Disentangle-StyleID · StyleID và Dual-Branch',
            brandTitle: 'Disentangle-StyleID · StyleID và Dual-Branch',
            brandSubtitle: 'Đối chiếu nhận dạng khuôn mặt xuyên phong cách (SKSF-A) và ảnh chụp (LFW View 2)',
            langAria: 'Ngôn ngữ',
            themeAria: 'Giao diện',
            themeLight: 'Sáng',
            themeDark: 'Tối',
            themeSystem: 'Hệ thống',
            presetsCardTitle: 'Cặp ảnh mẫu kiểm chứng (SKSF-A & LFW View 2)',
            labelPrefix: 'Nhãn',
            sameIdentity: 'Cùng danh tính',
            diffIdentity: 'Khác danh tính',
            sksfGroupLabel: 'SKSF-A · Nhận dạng xuyên phong cách (Ảnh chụp – Phác thảo · Minh họa Hình 5 bài báo)',
            lfwGroupLabel: 'LFW View 2 · Xác minh ảnh chụp thực tế',
            sksfPresets: [
                { id: 'sksf-0863', title: 'Cùng người · ID 124', note: 'Style 3 · Sửa lỗi (Fig. 5)' },
                { id: 'sksf-0027', title: 'Cùng người · ID 4', note: 'Style 7 · Sửa lỗi (Fig. 5)' },
                { id: 'sksf-0806', title: 'Cùng người · ID 116', note: 'Style 2 · Sửa lỗi (Fig. 5)' },
                { id: 'sksf-1599', title: 'Khác người · ID 95 vs. 127', note: 'Style 4 · Từ chối rõ hơn (Fig. 5)' },
            ],
            lfwPresets: [
                { id: 'lfw-1342', title: 'Cùng người', note: 'Một ảnh đeo kính râm' },
                { id: 'lfw-0557', title: 'Khác người', note: 'Cặp khó' },
                { id: 'lfw-0000', title: 'Cùng người', note: 'Cặp đối chứng' },
            ],
            imageTitles: ['Ảnh 1: Khuôn mặt tham chiếu', 'Ảnh 2: Khuôn mặt đối chiếu'],
            clearBtn: 'Xóa',
            dropTitle: 'Chọn hoặc kéo thả ảnh vào đây',
            thresholdLabel: 'Ngưỡng phân loại',
            modeLabel: 'Cấu hình so sánh',
            compareBtn: 'So sánh',
            modeOptions: {
                dual: 'Dual-Branch (Mặc định · Bài báo cuối)',
                raw: 'Disentangle ID512 (Nhánh danh tính)',
                dual_hp: 'Dual-Branch + Hard-Positive (Lưu trữ LFW)',
            },
            modeInfo: {
                dual: {
                    name: 'Dual-Branch',
                    mechanism: '50% StyleID (768D) + 50% Disentangle ID512 (512D)',
                },
                raw: {
                    name: 'Disentangle ID512',
                    mechanism: 'Nhánh danh tính ID512 (Soup S6 + A100)',
                },
                dual_hp: {
                    name: 'Dual-Branch + Hard-Positive (Lưu trữ)',
                    mechanism: '50% StyleID + 50% ID512 sau adapter Hard-Positive (biến thể thử nghiệm LFW, không có trong bài báo cuối)',
                },
            },
            hintPrimaryPre: 'Mặc định sử dụng ',
            hintPrimaryStrong: 'Dual-Branch',
            hintPrimaryPost: ' (ghép đều 50/50 cosine của StyleID 768D và Disentangle ID512, không dùng adapter) đúng theo bài báo cuối. Ngưỡng mặc định 0.30 tương ứng cột Acc@0.3.',
            hintHpTitle: 'Chú thích đính chính về Hard-Positive Adapter:',
            hintHpBodyPre: ' Chế độ ',
            hintHpEm: 'Dual-Branch + Hard-Positive',
            hintHpBodyMid: ' (chỉ bật được khi chọn cặp mẫu LFW View 2) là biến thể thử nghiệm lưu trữ đã được ',
            hintHpRemoved: 'gỡ khỏi bản thảo bài báo cuối',
            hintHpBodyPost: ' để giữ một kiến trúc thống nhất trên cả SKSF-A và LFW (LFW với adapter: 98.77% TPR@1%, 97.62% Acc@0.3, 0.999262 AUROC; không adapter trong bài báo cuối: 98.80% TPR@1%, 96.10% Acc@0.3, 0.999283 AUROC).',
            paperSksfTitle: 'SKSF-A trong bài báo cuối (Bảng 1 & Bảng 2 · Dual-Branch vs. StyleID)',
            paperSksfStats: 'TPR@1%: 94.24% (86.89%) · Acc@0.3: 97.28% (86.73%) · AUROC: 0.996774 (0.993052) · Rank-1: 88.17% (78.04%)',
            paperLfwTitle: 'LFW View 2 trong bài báo cuối (Bảng 4 · Dual-Branch vs. StyleID)',
            paperLfwStats: 'TPR@1%: 98.80% (94.33%) · Acc@0.3: 96.10% (97.45%) · AUROC: 0.999283 (0.997133)',
            hpAlertTitle: 'Đang xem biến thể lưu trữ (không nằm trong bài báo cuối)',
            hpAlertDesc: 'Cấu hình Dual-Branch + Hard-Positive áp dụng thêm adapter rank-32 lên nhánh ID512 cho riêng LFW. Bài báo cuối sử dụng thuần Dual-Branch (không adapter) trên cả SKSF-A và LFW.',
            loadingMsg: 'Đang nạp dữ liệu hoặc tính điểm. Lần đầu cần tải khoảng 2 GB, xem tiến độ trong terminal.',
            errNotImage: 'Tệp đã chọn không phải là ảnh.',
            errReadFile: 'Không đọc được tệp ảnh.',
            errStatus: code => `Mã lỗi ${code}`,
            errProcess: msg => `Lỗi khi xử lý: ${msg}`,
            errLoadPreset: msg => `Không nạp được cặp ảnh mẫu: ${msg}`,
            baselineRole: 'Mô hình đối chứng',
            proposedRole: 'Mô hình đề tài',
            baselineParts: 'Nhánh StyleID gốc (cố định)',
            dimFmt: d => `${d.toLocaleString('vi-VN')} chiều`,
            dimDeltaFmt: gap => `${gap >= 0 ? '+' : ''}${gap} chiều`,
            sameTag: 'Cùng danh tính (s ≥ ngưỡng)',
            diffTag: 'Khác danh tính (s < ngưỡng)',
            correctLabel: 'Đúng nhãn',
            wrongLabel: 'Sai nhãn',
            thresholdMark: th => `Ngưỡng ${th.toFixed(2)}`,
            tableTitle: 'Bảng thông số đối chiếu thực nghiệm',
            colMetric: 'Chỉ số',
            colBaseline: 'StyleID (đối chứng)',
            colDelta: 'Chênh lệch (Δ)',
            rowDecision: th => `Phán đoán tại ngưỡng ${th.toFixed(2)}`,
            rowDim: 'Kích thước vector so sánh',
            rowBaseDim: '768 chiều (StyleID)',
            rowMechanism: 'Cách tính biểu diễn',
            rowBaseMechanism: 'Không phân rã (học gộp)',
            agree: 'Hai mô hình đồng thuận',
            disagree: 'Hai mô hình phân kỳ',
            noteDual: 'Kết hợp hai nhánh',
            noteSingle: 'Nhánh danh tính',
            footer: 'Đề tài nghiên cứu: Disentangle-StyleID · PTIT',
        },
        en: {
            pageTitle: 'Disentangle-StyleID · StyleID vs. Dual-Branch',
            brandTitle: 'Disentangle-StyleID · StyleID vs. Dual-Branch',
            brandSubtitle: 'Cross-style (SKSF-A) and photographic (LFW View 2) face verification demo',
            langAria: 'Language',
            themeAria: 'Theme',
            themeLight: 'Light',
            themeDark: 'Dark',
            themeSystem: 'System',
            presetsCardTitle: 'Benchmark Sample Pairs (SKSF-A & LFW View 2)',
            labelPrefix: 'Ground truth',
            sameIdentity: 'Same identity',
            diffIdentity: 'Different identities',
            sksfGroupLabel: 'SKSF-A · Cross-Style Verification (Photo–Sketch · Paper Fig. 5)',
            lfwGroupLabel: 'LFW View 2 · Photographic Face Verification',
            sksfPresets: [
                { id: 'sksf-0863', title: 'Same identity · ID 124', note: 'Style 3 · Error corrected (Fig. 5)' },
                { id: 'sksf-0027', title: 'Same identity · ID 4', note: 'Style 7 · Error corrected (Fig. 5)' },
                { id: 'sksf-0806', title: 'Same identity · ID 116', note: 'Style 2 · Error corrected (Fig. 5)' },
                { id: 'sksf-1599', title: 'Different identities · ID 95 vs. 127', note: 'Style 4 · Stronger rejection (Fig. 5)' },
            ],
            lfwPresets: [
                { id: 'lfw-1342', title: 'Same identity', note: 'One photo with sunglasses' },
                { id: 'lfw-0557', title: 'Different identities', note: 'Hard negative pair' },
                { id: 'lfw-0000', title: 'Same identity', note: 'Reference positive pair' },
            ],
            imageTitles: ['Image 1: Reference Face', 'Image 2: Comparison Face'],
            clearBtn: 'Clear',
            dropTitle: 'Click or drag an image here',
            thresholdLabel: 'Classification threshold',
            modeLabel: 'Comparison configuration',
            compareBtn: 'Compare',
            modeOptions: {
                dual: 'Dual-Branch (Default · Final Paper)',
                raw: 'Disentangle ID512 (Identity Branch)',
                dual_hp: 'Dual-Branch + Hard-Positive (Archived LFW)',
            },
            modeInfo: {
                dual: {
                    name: 'Dual-Branch',
                    mechanism: '50% StyleID (768D) + 50% Disentangle ID512 (512D)',
                },
                raw: {
                    name: 'Disentangle ID512',
                    mechanism: 'Identity branch ID512 (S6 + A100 Soup)',
                },
                dual_hp: {
                    name: 'Dual-Branch + Hard-Positive (Archived)',
                    mechanism: '50% StyleID + 50% ID512 after Hard-Positive adapter (legacy LFW variant excluded from final paper)',
                },
            },
            hintPrimaryPre: 'Defaults to ',
            hintPrimaryStrong: 'Dual-Branch',
            hintPrimaryPost: ' (equal-weight 50/50 cosine fusion of StyleID 768D and Disentangle ID512, without adapter), matching the final manuscript. Default threshold 0.30 corresponds to Acc@0.3.',
            hintHpTitle: 'Clarification on Hard-Positive Adapter:',
            hintHpBodyPre: ' The ',
            hintHpEm: 'Dual-Branch + Hard-Positive',
            hintHpBodyMid: ' mode (available only for LFW View 2 sample pairs) is an archived exploratory variant ',
            hintHpRemoved: 'excluded from the final manuscript',
            hintHpBodyPost: ' so that a single unified architecture is evaluated on both SKSF-A and LFW (LFW with adapter: 98.77% TPR@1%, 97.62% Acc@0.3, 0.999262 AUROC; final manuscript without adapter: 98.80% TPR@1%, 96.10% Acc@0.3, 0.999283 AUROC).',
            paperSksfTitle: 'SKSF-A in Final Manuscript (Tables 1 & 2 · Dual-Branch vs. StyleID)',
            paperSksfStats: 'TPR@1%: 94.24% (86.89%) · Acc@0.3: 97.28% (86.73%) · AUROC: 0.996774 (0.993052) · Rank-1: 88.17% (78.04%)',
            paperLfwTitle: 'LFW View 2 in Final Manuscript (Table 4 · Dual-Branch vs. StyleID)',
            paperLfwStats: 'TPR@1%: 98.80% (94.33%) · Acc@0.3: 96.10% (97.45%) · AUROC: 0.999283 (0.997133)',
            hpAlertTitle: 'Viewing archived exploratory variant (excluded from final manuscript)',
            hpAlertDesc: 'Dual-Branch + Hard-Positive applies an extra rank-32 residual adapter on the ID512 branch for LFW only. The final manuscript uses pure Dual-Branch (no adapter) uniformly across SKSF-A and LFW.',
            loadingMsg: 'Loading checkpoints or computing similarity. First run downloads ~2 GB; check terminal for progress.',
            errNotImage: 'The selected file is not an image.',
            errReadFile: 'Failed to read the image file.',
            errStatus: code => `HTTP error ${code}`,
            errProcess: msg => `Processing error: ${msg}`,
            errLoadPreset: msg => `Failed to load sample pair: ${msg}`,
            baselineRole: 'Baseline Model',
            proposedRole: 'Proposed Model',
            baselineParts: 'Frozen official StyleID branch',
            dimFmt: d => `${d.toLocaleString('en-US')}-dim`,
            dimDeltaFmt: gap => `${gap >= 0 ? '+' : ''}${gap}-dim`,
            sameTag: 'Same identity (s ≥ threshold)',
            diffTag: 'Different identities (s < threshold)',
            correctLabel: 'Correct',
            wrongLabel: 'Incorrect',
            thresholdMark: th => `Threshold ${th.toFixed(2)}`,
            tableTitle: 'Experimental Comparison Summary',
            colMetric: 'Metric',
            colBaseline: 'StyleID (Baseline)',
            colDelta: 'Difference (Δ)',
            rowDecision: th => `Decision at threshold ${th.toFixed(2)}`,
            rowDim: 'Embedding dimensionality',
            rowBaseDim: '768-dim (StyleID)',
            rowMechanism: 'Representation scoring',
            rowBaseMechanism: 'Entangled visual projection',
            agree: 'Models agree',
            disagree: 'Models diverge',
            noteDual: 'Dual-branch fusion',
            noteSingle: 'Identity branch only',
            footer: 'Research Project: Disentangle-StyleID · Posts and Telecommunications Institute of Technology (PTIT)',
        },
    };

    const ICONS = {
        sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8ZM12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4',
        moon: 'M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z',
        system: 'M3 5h18v11H3zM8 20h8M12 16v4',
        image: 'M4 4h16v16H4zM4 16l4.5-4.5 4 4L15 13l5 5M15.5 8.5h.01',
        faces: 'M9 3H5a2 2 0 0 0-2 2v4M15 3h4a2 2 0 0 1 2 2v4M9 21H5a2 2 0 0 1-2-2v-4M15 21h4a2 2 0 0 0 2-2v-4M9 10h.01M15 10h.01M9 15c1.8 1.4 4.2 1.4 6 0',
    };
    const icon = (name, size = 16) => html`
        <svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
             strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d=${ICONS[name]} />
        </svg>`;

    const signed = (value, digits) => `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;

    function useLanguage() {
        const [lang, setLang] = useState(() => {
            const param = new URLSearchParams(location.search).get('lang');
            if (param === 'en' || param === 'vi') return param;
            try {
                const saved = localStorage.getItem(LANG_KEY);
                if (saved === 'en' || saved === 'vi') return saved;
            } catch (_) {}
            return 'vi';
        });
        useEffect(() => {
            document.documentElement.lang = lang;
            document.title = I18N[lang].pageTitle;
            try { localStorage.setItem(LANG_KEY, lang); } catch (_) {}
        }, [lang]);
        return { lang, setLang, t: I18N[lang] };
    }

    function useThemeMode() {
        const query = useMemo(() => matchMedia('(prefers-color-scheme: dark)'), []);
        const [mode, setMode] = useState(() => {
            try {
                const saved = localStorage.getItem(THEME_KEY);
                return ['light', 'dark'].includes(saved) ? saved : 'system';
            } catch (_) { return 'system'; }
        });
        const [systemDark, setSystemDark] = useState(query.matches);
        useEffect(() => {
            const onChange = event => setSystemDark(event.matches);
            query.addEventListener('change', onChange);
            return () => query.removeEventListener('change', onChange);
        }, [query]);
        const dark = mode === 'dark' || (mode === 'system' && systemDark);
        useEffect(() => {
            document.documentElement.dataset.theme = dark ? 'dark' : 'light';
            try { localStorage.setItem(THEME_KEY, mode); } catch (_) {}
        }, [dark, mode]);
        return { mode, setMode, dark };
    }

    function ImageCard({ title, src, disabled, onPick, onClear, t }) {
        const beforeUpload = file => {
            onPick(file);
            return Upload.LIST_IGNORE;
        };
        return html`
            <${Card} title=${title} extra=${src && html`
                <${Button} size="small" type="text" disabled=${disabled} onClick=${onClear}>${t.clearBtn}<//>`}>
                <${Upload.Dragger} accept="image/*" showUploadList=${false} disabled=${disabled}
                    beforeUpload=${beforeUpload}>
                    <div className="drop-body">
                        ${src ? html`<img src=${src} alt=${title} />` : html`
                            ${icon('image', 36)}
                            <div className="drop-title">${t.dropTitle}</div>
                            <div className="muted">JPG, PNG, WebP</div>`}
                    </div>
                <//>
            <//>`;
    }

    function ScoreCard({ role, title, dim, score, threshold, parts, truth, ours, t }) {
        const same = score >= threshold;
        const percent = value => Math.max(0, Math.min(100, (value + 1) * 50));
        return html`
            <${Card}>
                <div className="card-head">
                    <div>
                        <div className="role">${role}</div>
                        <h2>${title}</h2>
                    </div>
                    <${Tag} bordered=${false}>${dim}<//>
                </div>
                <div className=${`score num${ours ? ' ours' : ''}`}>${score.toFixed(4)}</div>
                <div className="tags">
                    <${Tag} color=${same ? 'success' : 'warning'}>
                        ${same ? t.sameTag : t.diffTag}
                    <//>
                    ${truth !== null && html`
                        <${Tag} color=${same === truth ? 'processing' : 'error'}>
                            ${same === truth ? t.correctLabel : t.wrongLabel}
                        <//>`}
                </div>
                <div className="parts num">${parts}</div>
                <div className="scale">
                    <div className=${`scale-fill${ours ? ' ours' : ''}`} style=${{ width: `${percent(score)}%` }}></div>
                    <div className="scale-mark" style=${{ left: `${percent(threshold)}%` }}>
                        <span className="num">${t.thresholdMark(threshold)}</span>
                    </div>
                </div>
                <div className="scale-ends num"><span>-1</span><span>Cosine similarity</span><span>+1</span></div>
            <//>`;
    }

    function Results({ result, mode, threshold, truth, boxRef, t }) {
        const selected = result.modes[mode];
        const info = t.modeInfo[mode] || { name: selected.name, mechanism: selected.mechanism };
        const base = result.styleid.similarity;
        const score = selected.similarity;
        const label = value => value >= threshold ? t.sameIdentity : t.diffIdentity;
        const dual = selected.dimension === 1280;
        const dimLabel = t.dimFmt(selected.dimension);
        const component = mode === 'dual_hp' ? result.id_hard_positive : result.soup_raw;
        const parts = dual
            ? `StyleID: ${base.toFixed(4)} · ID${mode === 'dual_hp' ? ' + HP' : ''}: ${component.similarity.toFixed(4)} · 50/50`
            : `ID512: ${result.soup_raw.similarity.toFixed(4)}`;
        const gap = selected.dimension - 768;
        const rows = [
            ['Cosine similarity', base.toFixed(4), score.toFixed(4), signed(score - base, 4)],
            [t.rowDecision(threshold), label(base), label(score),
                label(base) === label(score) ? t.agree : t.disagree],
            [t.rowDim, t.rowBaseDim, dimLabel, t.dimDeltaFmt(gap)],
            [t.rowMechanism, t.rowBaseMechanism, info.mechanism, dual ? t.noteDual : t.noteSingle],
        ].map(([metric, a, b, delta]) => ({ key: metric, metric, a, b, delta }));
        const columns = [
            { title: t.colMetric, dataIndex: 'metric' },
            { title: t.colBaseline, dataIndex: 'a', className: 'num' },
            { title: info.name, dataIndex: 'b', className: 'num' },
            { title: t.colDelta, dataIndex: 'delta', align: 'right', className: 'num' },
        ];
        return html`
            <div className="pair" ref=${boxRef}>
                <${ScoreCard} role=${t.baselineRole} title="StyleID (Yun et al., ACM TOG / SIGGRAPH 2026)"
                    dim=${t.dimFmt(768)} score=${base} threshold=${threshold} truth=${truth}
                    parts=${t.baselineParts} t=${t} />
                <${ScoreCard} ours role=${t.proposedRole} title=${info.name} dim=${dimLabel}
                    score=${score} threshold=${threshold} truth=${truth} parts=${parts} t=${t} />
            </div>
            <${Card} title=${t.tableTitle}>
                <${Table} columns=${columns} dataSource=${rows} pagination=${false}
                    size="middle" scroll=${{ x: 720 }} />
            <//>`;
    }

    function Demo({ themeMode, setThemeMode, lang, setLang, t }) {
        const [images, setImages] = useState([null, null]);
        const [preset, setPreset] = useState(null);
        const [mode, setMode] = useState('dual');
        const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
        const [result, setResult] = useState(null);
        const [device, setDevice] = useState(null);
        const [busy, setBusy] = useState(false);
        const [error, setError] = useState(null);
        const version = useRef(0);
        const resultBox = useRef(null);

        useEffect(() => {
            if (!result || !resultBox.current) return;
            const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
            resultBox.current.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'nearest' });
        }, [result]);

        function setCustomImage(index, data) {
            version.current += 1;
            setImages(current => current.map((item, i) => (i === index ? data : item)));
            setPreset(null);
            setResult(null);
            setError(null);
            setMode(current => (current === 'dual_hp' ? 'dual' : current));
        }

        function pickFile(index, file) {
            if (!file.type.startsWith('image/')) {
                setError(t.errNotImage);
                return;
            }
            const reader = new FileReader();
            reader.onload = () => setCustomImage(index, reader.result);
            reader.onerror = () => setError(t.errReadFile);
            reader.readAsDataURL(file);
        }

        async function readJson(response) {
            let data;
            try { data = await response.json(); } catch (_) { throw new Error(t.errStatus(response.status)); }
            if (!response.ok || data.error) {
                const detail = data.detail || data.error;
                throw new Error(typeof detail === 'string' ? detail : t.errStatus(response.status));
            }
            return data;
        }

        async function compare(nextMode, presetId) {
            const started = version.current;
            const payload = presetId ? { preset_id: presetId }
                : { img1_base64: images[0], img2_base64: images[1] };
            setBusy(true);
            setError(null);
            setResult(null);
            try {
                const data = await readJson(await fetch('/api/compare', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ...payload, threshold, mode: nextMode }),
                }));
                if (started !== version.current) return;
                setDevice(data.device);
                setResult(data);
            } catch (reason) {
                if (started === version.current) setError(t.errProcess(reason.message));
            } finally {
                setBusy(false);
            }
        }

        async function choosePreset(id) {
            const started = ++version.current;
            setBusy(true);
            setError(null);
            try {
                const data = await readJson(await fetch(`/api/preset/${id}`));
                if (started !== version.current) { setBusy(false); return; }
                setImages([data.img1, data.img2]);
                setPreset(data);
                setMode('dual');
            } catch (reason) {
                if (started === version.current) setError(t.errLoadPreset(reason.message));
                setBusy(false);
                return;
            }
            await compare('dual', id);
        }

        function changeMode(next) {
            setMode(next);
            if (result && !result.modes[next]) compare(next, preset && preset.id);
        }

        const ready = images[0] && images[1];
        const truth = preset
            ? (typeof preset.same_identity === 'boolean'
                ? preset.same_identity
                : preset.ground_truth === 'Cùng danh tính')
            : null;
        const canUseHp = Boolean(preset && preset.supports_hp);
        const themeOption = (value, iconName, label) => ({
            value, label: html`<span className="theme-option">${icon(iconName)}${label}</span>`,
        });
        const updateThreshold = value => { if (typeof value === 'number') setThreshold(value); };

        return html`
            <header className="top"><div className="wrap">
                <div className="brand">
                    ${icon('faces', 34)}
                    <div>
                        <h1>${t.brandTitle}</h1>
                        <p>${t.brandSubtitle}</p>
                    </div>
                </div>
                <div className="top-tools">
                    ${device && html`<${Tag} bordered=${false}>${device}<//>`}
                    <${Segmented} aria-label=${t.langAria} value=${lang} onChange=${setLang} options=${[
                        { value: 'vi', label: 'VI' },
                        { value: 'en', label: 'EN' },
                    ]} />
                    <${Segmented} aria-label=${t.themeAria} value=${themeMode} onChange=${setThemeMode} options=${[
                        themeOption('light', 'sun', t.themeLight),
                        themeOption('dark', 'moon', t.themeDark),
                        themeOption('system', 'system', t.themeSystem),
                    ]} />
                </div>
            </div></header>

            <main className="wrap">
                <${Card} title=${t.presetsCardTitle} extra=${preset && html`
                    <${Tag} color=${truth ? 'success' : 'warning'}>
                        ${preset.dataset === 'sksf' ? 'SKSF-A' : 'LFW'} · ${t.labelPrefix}: ${truth ? t.sameIdentity : t.diffIdentity}
                    <//>`}>
                    <div className="preset-group">
                        <p className="preset-group-label">${t.sksfGroupLabel}</p>
                        <div className="presets presets-sksf">
                            ${t.sksfPresets.map(item => html`
                                <button type="button" key=${item.id} className="preset" disabled=${busy}
                                    aria-pressed=${Boolean(preset && preset.id === item.id)}
                                    onClick=${() => choosePreset(item.id)}>
                                    <strong>${item.title}</strong><span>${item.note} · ${item.id}</span>
                                </button>`)}
                        </div>
                    </div>
                    <div className="preset-group">
                        <p className="preset-group-label">${t.lfwGroupLabel}</p>
                        <div className="presets">
                            ${t.lfwPresets.map(item => html`
                                <button type="button" key=${item.id} className="preset" disabled=${busy}
                                    aria-pressed=${Boolean(preset && preset.id === item.id)}
                                    onClick=${() => choosePreset(item.id)}>
                                    <strong>${item.title}</strong><span>${item.note} · ${item.id}</span>
                                </button>`)}
                        </div>
                    </div>
                <//>

                <div className="pair">
                    ${t.imageTitles.map((title, index) => html`
                        <${ImageCard} key=${index} title=${title} src=${images[index]} disabled=${busy}
                            onPick=${file => pickFile(index, file)}
                            onClear=${() => setCustomImage(index, null)} t=${t} />`)}
                </div>

                <${Card}>
                    <div className="controls">
                        <div>
                            <div className="field-head">
                                <span>${t.thresholdLabel}</span>
                                <${InputNumber} aria-label=${t.thresholdLabel} size="small" min=${0.1} max=${0.9}
                                    step=${0.01} precision=${2} value=${threshold} onChange=${updateThreshold} />
                            </div>
                            <${Slider} min=${0.1} max=${0.9} step=${0.01} value=${threshold}
                                onChange=${updateThreshold} tooltip=${{ open: false }}
                                marks=${{ 0.1: '0.10', 0.3: '0.30', 0.9: '0.90' }} />
                        </div>
                        <div>
                            <div className="field-head"><span>${t.modeLabel}</span></div>
                            <${Select} aria-label=${t.modeLabel} style=${{ width: '100%' }} size="large"
                                value=${mode} disabled=${busy} onChange=${changeMode}
                                options=${Object.entries(t.modeOptions).map(([value, label]) => ({
                                    value, label, disabled: value === 'dual_hp' && !canUseHp,
                                }))} />
                        </div>
                        <${Button} type="primary" size="large" loading=${busy} disabled=${!ready}
                            onClick=${() => compare(mode, preset && preset.id)}>${t.compareBtn}<//>
                    </div>
                    <p className="hint">
                        ${t.hintPrimaryPre}<strong>${t.hintPrimaryStrong}</strong>${t.hintPrimaryPost}
                    </p>
                    <p className="hint">
                        <strong>${t.hintHpTitle}</strong>${t.hintHpBodyPre}<em>${t.hintHpEm}</em>${t.hintHpBodyMid}<strong>${t.hintHpRemoved}</strong>${t.hintHpBodyPost}
                    </p>
                    <div className="paper-summary num">
                        <div className="paper-metric">
                            <strong>${t.paperSksfTitle}</strong>
                            <span>${t.paperSksfStats}</span>
                        </div>
                        <div className="paper-metric">
                            <strong>${t.paperLfwTitle}</strong>
                            <span>${t.paperLfwStats}</span>
                        </div>
                    </div>
                <//>

                ${mode === 'dual_hp' && html`<${Alert} type="info" showIcon
                    message=${t.hpAlertTitle}
                    description=${t.hpAlertDesc} />`}

                ${error && html`<${Alert} type="error" showIcon closable message=${error}
                    onClose=${() => setError(null)} />`}
                ${busy && html`<div className="loading" role="status">
                    <${Spin} size="large" />
                    <p className="muted">${t.loadingMsg}</p>
                </div>`}
                ${result && result.modes[mode] && html`<${Results} result=${result} mode=${mode}
                    threshold=${threshold} truth=${truth} boxRef=${resultBox} t=${t} />`}
            </main>
            <footer>${t.footer}</footer>`;
    }

    function Root() {
        const { mode, setMode, dark } = useThemeMode();
        const { lang, setLang, t } = useLanguage();
        const config = {
            algorithm: dark ? theme.darkAlgorithm : theme.defaultAlgorithm,
            token: {
                colorPrimary: dark ? '#1fa899' : '#0b7a70',
                colorInfo: dark ? '#4f9cf0' : '#1d5fbf',
                colorSuccess: dark ? '#62c46a' : '#2b7a33',
                colorWarning: dark ? '#e0a040' : '#965600',
                colorError: dark ? '#f0696c' : '#c4262e',
                colorBgContainer: dark ? '#161f1e' : '#ffffff',
                colorBgElevated: dark ? '#1d2827' : '#ffffff',
                colorBorderSecondary: dark ? '#2b3836' : '#dde5e5',
                borderRadius: 8,
                borderRadiusLG: 12,
                fontSize: 15,
                fontFamily: "'Segoe UI', system-ui, -apple-system, Roboto, sans-serif",
            },
            components: {
                Slider: dark ? { trackBg: '#1fa899', trackHoverBg: '#3cc4b4', handleColor: '#3cc4b4', dotActiveBorderColor: '#3cc4b4' } : {},
                Segmented: dark ? { trackBg: '#0e1514', itemSelectedBg: '#2b3836' } : {},
            },
        };
        return html`<${ConfigProvider} theme=${config}>
            <${Demo} themeMode=${mode} setThemeMode=${setMode} lang=${lang} setLang=${setLang} t=${t} />
        <//>`;
    }

    ReactDOM.createRoot(document.getElementById('root')).render(html`<${Root} />`);
})();
