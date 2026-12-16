function summarize16(partial)
% Rebuild only from saved endpoints. No solve or NN inference.
arguments
    partial logical = false
end
p=config16; out=fullfile(p.data,'summary');
if partial, out=fullfile(p.data,'preview'); end
if ~isfolder(out), mkdir(out); end
t0=ledger(p,"TMM","coarse");
t1=ledger(p,"TMM","fine");
assert(height(t0)==256 && height(t1)==107);
corr=readtable(fullfile(p.data,'corrected.csv'),'TextType','string');
assert(height(corr)==107);
results=table; bygroup=table; offline=table;
for job=["TMM" p.jobs]
    if partial && ~isfile(fullfile(p.data,'paths',job+"_fine.csv")), continue; end
    if job~="TMM"
        d=readtable(fullfile(p.data,'models',job,'offline.csv'));
        offline=[offline;table(job,height(d),mean(d.density_rel),median(d.density_rel),...
            mean(d.charge_rel),'VariableNames',{'method','states','mean_n','median_n','mean_Q'})]; %#ok<AGROW>
    end
    for scale=["coarse" "fine"]
        t=ledger(p,job,scale); ref=t0;
        if scale=="fine", ref=t1; end
        assert(isequal(t(:,[2 4]),ref(:,[2 4])));
        assert(all(t.job==job));
        t.scale=repmat(scale,height(t),1);
        t.paired=logical(t.converged & ref.converged);
        t.TMM_ms=ref.solve_ms;
        t.TMM_J=ref.J;
        t.corrected_J=nan(height(t),1);
        t.U_rel=t.corrected_J; t.J_rel=t.U_rel;
        t.corrected_U_rel=t.U_rel; t.corrected_J_rel=t.U_rel;
        t.corrected_ratio=t.U_rel; t.left_diff_eV=t.U_rel;
        [inwin,k]=ismember([t.curve t.mV],[corr.curve corr.mV],'rows');
        t.corrected_J(inwin)=corr.J(k(inwin));
        for i=find(t.converged)'
            c=t.curve(i); b=t.mV(i);
            e=endpoint(p,scale,job,c,b);
            if t.paired(i)
                f=endpoint(p,scale,"TMM",c,b);
                t.U_rel(i)=potential_gap(e,f);
                t.left_diff_eV(i)=abs(e.U(1)-f.U(1))/1.60218;
                if b>0 && t.current_ok(i) && ref.current_ok(i)
                    t.J_rel(i)=abs(e.J-f.J)/abs(f.J);
                end
            end
            if inwin(i)
                alt=load(fullfile(p.data,'corrected',sprintf('c%d',c),sprintf('b%03d.mat',b)));
                assert(alt.ok && alt.e.v(1)==0 && alt.e.J>0);
                t.corrected_U_rel(i)=potential_gap(e,alt.e);
                if t.current_ok(i)
                    t.corrected_ratio(i)=e.J/alt.e.J;
                    t.corrected_J_rel(i)=abs(t.corrected_ratio(i)-1);
                end
            end
        end
        results=[results;t]; %#ok<AGROW>
        for g=unique(t.stratum)'
            z=t(t.stratum==g,:);
            P=z.paired; speed=NaN; total=NaN;
            if job~="TMM"
                if any(P), speed=sum(z.TMM_ms(P))/sum(z.solve_ms(P)); end
                total=sum(z.TMM_ms)/sum(z.solve_ms);
            end
            row=table(job,g,height(z),sum(z.converged),sum(z.flag_shift & z.converged),...
                sum(P),sum(isfinite(z.J_rel)),mean(z.U_rel,'omitnan'),median(z.U_rel,'omitnan'),...
                mean(z.J_rel,'omitnan'),mean(z.updates(P),'omitnan'),sum(z.solve_ms)/1000,...
                speed,total,sum(isfinite(z.corrected_J_rel)),mean(z.corrected_J_rel,'omitnan'),...
                sum(z.corrected_ratio>10),'VariableNames',{'job','stratum','planned','converged',...
                'large_shift','paired','current_pairs','U_mean','U_median','J_mean','paired_updates',...
                'attempt_s','paired_speedup','all_cost_ratio','corrected_pairs','J_vs_corrected','above_10x_corrected'});
            bygroup=[bygroup;row]; %#ok<AGROW>
        end
    end
end
if ~partial
    assert(height(results)==363*10 && height(offline)==9);
end
writetable(results,fullfile(out,'all_points.csv'));
writetable(bygroup,fullfile(out,'metrics.csv'));
if height(offline), writetable(offline,fullfile(out,'offline.csv')); end
writetable(results(~results.converged | results.flag_shift | ~results.current_ok,:),fullfile(out,'flags.csv'));
writetable(results(isfinite(results.corrected_J),:),fullfile(out,'window_comparison.csv'));
disp(bygroup(bygroup.stratum=="baseline",:));
plot16(p,out,results,corr);
if ~partial
    save16(fullfile(out,'complete.mat'),struct('jobs',p.jobs,'rows',height(results),'time',datetime('now')));
end
end

function z=ledger(p,job,scale)
z=readtable(fullfile(p.data,'paths',job+"_"+scale+".csv"),'TextType','string');
for name=["converged","flag_shift","current_ok"]
    if isstring(z.(name))
        assert(all(ismember(lower(z.(name)),["true","false"])));
        z.(name)=lower(z.(name))=="true";
    end
    z.(name)=logical(z.(name));
end
end

function e=endpoint(p,scale,job,c,b)
s=load(fullfile(p.data,'paths',scale,job,sprintf('c%d',c),sprintf('b%03d.mat',b)),'endpoint');
e=s.endpoint;
assert(e.v(1)==0 && abs(b/1000-e.V)<1e-12 && isequal(e.v,e.U-e.U(1)));
end

function v=potential_gap(e,f)
v=NaN;
if norm(f.v)>1e-14, v=norm(e.v-f.v)/norm(f.v); end
end
