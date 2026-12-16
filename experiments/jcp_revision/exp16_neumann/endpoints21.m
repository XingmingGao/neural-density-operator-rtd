function endpoints21(kind)
% Endpoint responses reuse the corresponding TMM scan, not the same TMM
% endpoint for all update rules. "aa" here means AA(3) + Aitken.
p=config17; old=config16;
kind=string(kind); assert(ismember(kind,["trial","ood","half","aa"]));
s=load(fullfile(p.original,'dataset.mat'),'st');
root=fullfile(p.root,'run06');
check=load(fullfile(root,'network','pass.mat'));
assert(isequal(check.source,fileread(fullfile(p.root,'nn21.py'))));
assert(isequal(check.call,fileread(which('network_jac21'))));
out=fullfile(root,'endpoints',kind); if ~isfolder(out), mkdir(out); end
if kind~="trial"
    assert(isfile(fullfile(root,'endpoints','trial','complete.mat')));
    key=p; key.data=fullfile(root,'endpoints');
    freeze16(key,"prediction",["endpoints21","prediction21","linear21","network_jac21",...
        "network17","network16","features16","transport_frame","rtd_density","rtd_wave",...
        "frozen21","rtd_step","rtd_device","call16"]);
end
src=fullfile(root,'response',kind);
plan=load(fullfile(src,'complete.mat'),'metrics','kind'); assert(plan.kind==kind);
G=plan.metrics;
jobs=["FNO_50","C_50"];
if kind=="half" || kind=="aa", jobs=[setdiff(old.jobs,p.jobs,'stable'),p.jobs]; end
if kind=="trial"
    assert(height(G)==3);
    jobs=[jobs,"MLP_49"];
end
M=table;
for job=jobs
    model=network17(job,false);
    w=p.original; if ismember(job,p.jobs), w=p.data; end
    key=jsondecode(fileread(fullfile(w,'models',job,'done.json')));
    assert(key.epochs==1500);
    dest=fullfile(out,job); if ~isfolder(dest), mkdir(dest); end
    rows=table; ef=NaN;
    for i=1:height(G)
        b=G.mV(i); c=G.curve(i); source=G.source(i);
        if kind=="trial" && job=="MLP_49" && source~="half", continue; end
        if p.ef(c+1)~=ef, ef=p.ef(c+1); d=rtd_device(ef); end
        name=sprintf('c%d_b%03d.mat',c,b);
        r=load(fullfile(src,name));
        assert(r.ef==ef && r.row.ok==G.ok(i) && r.source==source);
        if source=="half"
            input=fullfile(w,'paths','coarse',job,"c"+c,sprintf('b%03d.mat',b));
            f=load(input); a=f.a; a.ok=a.passed; a.n=a.ns(:,end);
        elseif source=="aa"
            stage="variants"; if ismember(job,["FNO_50","C_50"]), stage="core"; end
            input=fullfile(p.data,'mixed',stage,job+"__aa_aitken__pure",name);
            f=load(input); a=f.a;
        else
            input=fullfile(p.root,'run03','ood','full',job,"c"+c,sprintf('ood_b%03d.mat',b));
            f=load(input); a=f.a;
        end
        assert(f.job==job && a.V==b/1000);
        if source~="half", assert(a.rule=="aa_aitken" && a.route=="pure"); end
        file=char(fullfile(dest,name));
        if isfile(file)
            y=load(file);
            assert(isequaln(y.U,a.U) && isequaln(y.ref,r.U) && strcmp(y.weights,key.weights));
            row=y.row;
        else
            [q,z]=prediction21(d,b/1000,a,r,model,s.st);
            sensitive=G.ok(i) && max([G.shift_rel(i),G.lr_freeze(i),G.lr_adapt(i),G.mid_adapt(i)])>1e-3;
            row=[table(job,source,c,b,G.ok(i),a.ok,sensitive,a.updates,...
                'VariableNames',{'job','rule','curve','mV','TMM_ok','NN_ok','sensitive','updates'}),q];
            save16(file,struct('row',row,'z',z,'U',a.U,'ref',r.U,'weights',key.weights));
        end
        rows=[rows;row]; %#ok<AGROW>
    end
    writetable(rows,fullfile(dest,'metrics.csv'));
    M=[M;rows]; %#ok<AGROW>
    writetable(M,fullfile(out,'metrics.csv'));
    pair=rows.TMM_ok & rows.NN_ok;
    fprintf('%s %s paired %d/%d, medians: E_D %.5g rho %.5g fixed %.4g adaptive %.4g\n',...
        kind,job,nnz(pair),height(rows),median(rows.ref_D_rel(rows.TMM_ok)),median(rows.rho_hat(pair)),...
        median(rows.fixed_gap(pair)),median(rows.adaptive_gap(pair)));
end
if kind~="trial", assert(height(M)==height(G)*numel(jobs)); end
save16(char(fullfile(out,'complete.mat')),struct('time',datetime('now'),'jobs',jobs,'kind',kind,'metrics',M));
fprintf('PREDICTION_COMPLETE %s\n',kind);
end
