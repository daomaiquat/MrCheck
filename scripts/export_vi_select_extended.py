"""Export compact review evidence only after all five models are verified."""
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import shutil
from vi.model_pool.contracts import ROOT, read_rows, row_id, sha256, write_json, write_rows
from vi.model_pool_extra.runner import registry


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def literal_changes(source,target):
    a,b=source.split(),target.split()
    return '; '.join(json.dumps(' '.join(a[i:j]),ensure_ascii=False)+' → '+
        json.dumps(' '.join(b[k:l]),ensure_ascii=False)
        for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal')


def micro(rows):
    tp,fp,fn=[sum(r[k] for r in rows) for k in ['tp','fp','fn']]
    den=1.25*tp+.25*fn+fp
    return {'n':len(rows),'tp':tp,'fp':fp,'fn':fn,'f0.5':1.25*tp/den if den else 0.,
        'n_exact':sum(r['exact_multiref'] for r in rows)}


def export(run_dir,archive,output,overlap=None):
    run_dir=Path(run_dir);output=Path(output);v=load(run_dir/'verification.json')
    if not v.get('all_five_models_verified') or not v.get('all_requested_runs_verified'):
        raise ValueError('Export requires a verified complete five-model experiment')
    if sha256(archive)!=v['archive_sha256']:raise ValueError('Archive differs from verified evidence')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(run_dir/'verification.json',output/'verification.json')
    specifications=registry();index={'archive_path':str(archive),'archive_sha256':v['archive_sha256'],
        'source_run_dir':str(run_dir),'colab_url':'https://colab.research.google.com/drive/1zX0ecxnalSRO3GtTbCYDePIiY5HTRI9X',
        'runs':{},'models':specifications}
    main_reports={};sensitivity={}
    audit=load(overlap) if overlap else None
    public_flags=set()
    if audit:
        for name,s in audit['sources'].items():
            if name.startswith('public_'):
                public_flags.update(s.get('exact_ids',[]));public_flags.update(s.get('contained_exact_ids',[]))
    for name in v['runs']:
        run=run_dir/name/'full';m=load(run/'manifest.json')
        index['runs'][name]={'manifest_sha256':sha256(run/'manifest.json'),
            'outputs_sha256':m['outputs_sha256'],'extra_code_sha256':m['extra_code_sha256'],
            'original_code_sha256':m['environment']['code_sha256']}
    lines=['# SELECT mở rộng và kiểm tra chức năng', '',
        'Đã chạy và tải artifact về, kiểm SHA/ID/text gốc và chấm lại toàn bộ điểm của **5 model**. '
        'Mỗi cấu hình SELECT có 1.393 câu / 1.667 slot; probe riêng có 48 mẫu tự soạn. FINAL giữ khóa.', '',
        '[PR #2](https://github.com/daomaiquat/MrCheck/pull/2) · '
        '[Notebook](https://colab.research.google.com/drive/1zX0ecxnalSRO3GtTbCYDePIiY5HTRI9X)', '',
        '## Cấu hình main trên SELECT', '',
        'Ba main cũ giữ nguyên bằng chứng ngày 13/12; hai main thêm chạy với cấu hình đã khóa trong '
        '`vi/model_pool_extra/models.json`. Oracle bên dưới dùng cấu hình beam4 top3 riêng.','',
        '| Model | TP/FP/FN | P | R | F0.5 | F1 | Exact/N |',
        '|---|---|---:|---:|---:|---:|---|']
    for key in specifications:
        if key in ['bmd_base','protonx_legal']:
            main=load(run_dir/key/'select/main/full/report.json')
            main_path=run_dir/key/'select/main/full/per_sentence.jsonl'
        else:
            main=load(ROOT/'reports/vi/model_pool_select_full'/key/'select.report.json')
            main_path=ROOT/'runs/vi/colab_select_full_20261213'/key/'main/seed7/select.per_sentence.jsonl'
        main_reports[key]=main;metrics=main['metrics']
        lines.append(f"| {key} | {metrics['tp']}/{metrics['fp']}/{metrics['fn']} | "
            f"{metrics['precision']:.2%} | {metrics['recall']:.2%} | {metrics['f0.5']:.2%} | "
            f"{metrics['f1']:.2%} | {metrics['n_exact_multiref']}/1393 |")
        if audit and main_path.exists():
            rows=read_rows(main_path)
            sensitivity[key]={
                'public_exact_or_contained_flag':micro([r for r in rows if f'{r["para_id"]}:{r["sent_idx"]}' in public_flags]),
                'not_flagged_by_checked_public_sources':micro([r for r in rows if f'{r["para_id"]}:{r["sent_idx"]}' not in public_flags])}
    lines+=['','SELECT không có câu sạch; clean-change của SELECT vẫn là null. '
        'Các số thay đổi câu sạch ở phần probe có mẫu số riêng là 24.', '',
        '## Beam4 top3 và oracle của pool', '',
        'Rank 0 là output đứng đầu của chính cấu hình này. Exact-any-beam kiểm có ít nhất một beam '
        'khớp tham chiếu. Union slot recall hợp bit slot đúng qua các beam; các slot có thể nằm ở '
        'những câu khác nhau. Hai oracle là trần của pool được trả về, không phải điểm top-1.', '',
        '| Model | Rank0 F0.5 | Rank0 exact | Any-beam exact | Union slot recall | Chuỗi / text khác nhau |',
        '|---|---:|---:|---:|---:|---|']
    for key in specifications:
        row=v['runs'][f'{key}/select/beam4_top3'];m=row['metrics'];o=row['beam_oracle']
        lines.append(f"| {key} | {m['f0.5']:.2%} | {m['n_exact_multiref']}/1393 | "
            f"{o['n_exact_any_beam']}/1393 | {o['union_correct_slots']}/1667 | "
            f"{o['total_sequences']} / {o['total_unique_sequences']} |")
    lines+=['','## Bộ probe tự soạn', '',
        '24 câu sạch, 8 OCR mô phỏng, 8 chuỗi Telex chưa qua IME và 8 đoạn hai câu có lỗi trật tự từ. '
        'Cấu hình main nhận chung đoạn hai câu. Đây là kiểm tra chức năng quy mô nhỏ; không đại diện '
        'lỗi OCR/keyboard thực tế và không chứng minh suy luận liên câu. Một gold cố định có thể '
        'không bao quát mọi cách diễn đạt hợp lệ. Không dùng kết quả để thay cấu hình.', '',
        '| Model | Câu sạch bị đổi | OCR exact | Telex thô exact | Hai câu exact |',
        '|---|---:|---:|---:|---:|']
    for key in specifications:
        d=v['runs'][f'{key}/diagnostics/main']['metrics']
        lines.append(f"| {key} | {d['clean']['n_changed']}/24 | {d['ocr_synthetic']['n_exact']}/8 | "
            f"{d['telex_raw_synthetic']['n_exact']}/8 | {d['grammar_two_sentence']['n_exact']}/8 |")
    lines+=['','## Chi phí và sự kiện độ dài', '',
        'T4, float32, batch 1; thời gian gồm tokenize/generate/decode, đồng bộ CUDA và loại load/warm-up. '
        'VRAM là peak allocated của PyTorch. Cờ cap là chạm giới hạn token, chưa tự chứng minh câu bị cắt.', '',
        '| Model / mode | Giây | Câu/s | p50/p95 (s) | Allocated MiB | Fallback | Chuỗi cap |',
        '|---|---:|---:|---|---:|---:|---:|']
    for name,row in v['runs'].items():
        if '/select/' not in name:continue
        t=row['timing'];c=row['counts']
        fallback=sum(c.get(k,0) for k in ['too_long','empty','runtime_error'])
        lines.append(f"| {name.replace('/select/',' / ')} | {t['inference_seconds']:.2f} | "
            f"{t['sentences_per_second']:.3f} | {t['latency_p50_seconds']:.3f}/{t['latency_p95_seconds']:.3f} | "
            f"{t['peak_vram_allocated_bytes']/2**20:.2f} | {fallback} | {c.get('capped_sequences',0)} |")
    lines+=['','## Bằng chứng và phạm vi', '',
        'Mỗi thư mục model có phân tích, tất cả 48 prediction probe và ví dụ beam có ID. '
        'Hai model mới có thêm 5 ca main exact và 5 ca chưa exact đầu tiên trong snapshot. '
        'Các ví dụ minh họa không được dùng làm tỷ lệ của một nhóm lỗi.', '',
        f"ZIP đầy đủ local: `{archive}`; SHA-256 `{v['archive_sha256']}`. "
        'Full predictions, mọi beam, per-sentence metrics, manifest và source đã chạy ở trong ZIP. '
        'Git lưu bằng chứng nhỏ; weights và output đầy đủ tiếp tục nằm trong thư mục ignore.', '',
        '[verification.json](verification.json) chứa điểm đã tính lại. '
        '[evidence_index.json](evidence_index.json) ghim hash manifest/output/source từng lượt.', '',
        'Đánh giá overlap và các khoảng chưa kiểm chứng được trình bày trong '
        '[báo cáo overlap](overlap/README.md). Nguồn public đã quét không thay thế toàn bộ corpus '
        'private, pretraining hay các vòng continued training.']
    for key,spec in specifications.items():
        folder=output/key;folder.mkdir()
        diagnostics=read_rows(run_dir/key/'diagnostics/main/full/per_sentence.jsonl')
        write_rows(folder/'diagnostics.jsonl',diagnostics)
        beam_run=run_dir/key/'select/beam4_top3/full'
        beam_rows=read_rows(beam_run/'per_sentence.jsonl')
        oracle={row_id(r):r for r in read_rows(beam_run/'oracle.per_sentence.jsonl')}
        selected=[r for r in beam_rows if not r['exact_multiref'] and oracle[row_id(r)]['oracle_exact']][:5]
        selected += [r for r in beam_rows if not oracle[row_id(r)]['oracle_exact'] and
            oracle[row_id(r)]['union_matched_slot_bits'].bit_count()>r['matched_slot_bits'].bit_count()][:3]
        write_rows(folder/'beam_pool_cases.jsonl',[r|{'oracle':oracle[row_id(r)]} for r in selected])
        m=main_reports[key]['metrics'];pool=v['runs'][f'{key}/select/beam4_top3'];o=pool['beam_oracle']
        text=[f'# {key}: kết quả và ví dụ', '', f"Model: [{spec['model_id']}]({spec['source_url']}); revision `{spec['revision']}`.", '',
            f"Main SELECT: TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']}; P={m['precision']:.6f}; R={m['recall']:.6f}; "
            f"F0.5={m['f0.5']:.6f}; F1={m['f1']:.6f}; exact đa ref={m['n_exact_multiref']}/1393.", '',
            f"Beam4 top3: rank0 exact={pool['metrics']['n_exact_multiref']}; any-beam exact={o['n_exact_any_beam']}; "
            f"union slot đúng={o['union_correct_slots']}/1667. Xem [ví dụ pool](beam_pool_cases.jsonl).", '',
            '## Probe từng nhóm', '', '| Nhóm | N | Exact | Token-exact | Bị đổi |', '|---|---:|---:|---:|---:|']
        for group,d in v['runs'][f'{key}/diagnostics/main']['metrics'].items():
            text.append(f"| {group} | {d['n']} | {d['n_exact']} | {d['n_token_exact']} | {d['n_changed']} |")
        text+=['','Cột bị đổi so với input gốc. Với nhóm clean, đó là thay đổi trên câu được gán sạch; '
            'với câu lỗi, thay đổi chưa có nghĩa đã sửa đúng. [48 prediction đầy đủ](diagnostics.jsonl).', '',
            '## Câu sạch bị đổi', '']
        changed=[r for r in diagnostics if r['group']=='clean' and r['changed']]
        if not changed:text.append('Không đổi câu nào trong 24 mẫu sạch này. Chưa đủ để kết luận an toàn trên văn bản khác.')
        for r in changed[:5]:
            text += [f"- `{r['para_id']}`: {literal_changes(r['text'],r['prediction'])}.",
                '  - Input: '+json.dumps(r['text'],ensure_ascii=False),
                '  - Prediction: '+json.dumps(r['prediction'],ensure_ascii=False)]
        numbered=[r for r in diagnostics if r['group']=='clean' and re.search(r'\d',r['text'])]
        number_changes=[r for r in numbered if re.findall(r'\d+(?:[.,:/-]\d+)*',r['text'])!=re.findall(r'\d+(?:[.,:/-]\d+)*',r['prediction'])]
        text += ['',f'Kiểm tra mô tả sau chạy: {len(number_changes)}/{len(numbered)} câu sạch có chữ số bị đổi danh sách chuỗi số '
            '(regex số và dấu phân cách). Đây là cờ thay đổi literal, không phải đánh giá ngữ nghĩa số liệu.', '',
            '## Ví dụ lỗi và giới hạn', '']
        for group in ['ocr_synthetic','telex_raw_synthetic','grammar_two_sentence']:
            group_rows=[r for r in diagnostics if r['group']==group]
            for exact in [True,False]:
                examples=[r for r in group_rows if r['exact']==exact][:2]
                text += [f"### {group}: {'exact' if exact else 'chưa exact'} ({len(examples)} ví dụ đầu)", '']
                for r in examples:
                    text += [f"- `{r['para_id']}`",'  - Input: '+json.dumps(r['text'],ensure_ascii=False),
                        '  - Prediction: '+json.dumps(r['prediction'],ensure_ascii=False),
                        '  - Gold: '+json.dumps(r['target'],ensure_ascii=False)]
        if key in ['bmd_base','protonx_legal']:
            rows=read_rows(run_dir/key/'select/main/full/per_sentence.jsonl')
            cases=[r|{'case_group':'exact'} for r in rows if r['exact_multiref']][:5]
            cases += [r|{'case_group':'not_exact'} for r in rows if not r['exact_multiref']][:5]
            write_rows(folder/'main_cases.jsonl',cases)
            text+=['','[Main: 5 thành công và 5 thất bại đầu](main_cases.jsonl).', '',spec['assumptions']]
        else:text+=['',f'[Phân tích main đã bàn giao](../../model_pool_select_full/{key}/analysis_vi.md).']
        text+=['','Trên SELECT và bộ probe này, các số trên chỉ mô tả đúng cấu hình đã khóa. '
            'Đổi tên, dấu câu hoặc số cần đọc từng output trước khi tích hợp tự động; không lấy oracle '
            'làm kết quả triển khai. Chưa có bảo đảm về câu sạch trên quần thể, OCR/Telex thực tế, '
            'ngữ pháp nhiều câu hay việc chưa xuất hiện trong toàn bộ dữ liệu huấn luyện.', '']
        (folder/'analysis.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')
    if sensitivity:
        write_json(output/'overlap_sensitivity.json',{'rule':'input or primary target normalized whole-field/contained match in any checked public corpus; post-hoc descriptive strata',
            'not_a_decontaminated_benchmark':True,'flagged_ids':sorted(public_flags),'main_metrics':sensitivity})
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    index['files_sha256']={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output/'evidence_index.json',index)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    parser.add_argument('--archive',required=True);parser.add_argument('--output',required=True);parser.add_argument('--overlap')
    export(**vars(parser.parse_args()))
