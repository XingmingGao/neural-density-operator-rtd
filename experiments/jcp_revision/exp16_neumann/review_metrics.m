function review_metrics(inputs,runRoot,sensitivity,refinedPost)
% Reproduce the additional statistics without solving, training or differentiating.
% With four arguments, also extract the small tables from completed runs.
read=@(name) readtable(fullfile(inputs,name+".csv"),'TextType','string','VariableNamingRule','preserve');
seeds=[50 1 2]; models=["FNO","C"];
if nargin==4
    offline=read("offline"); times=table;
    for model=models
        for seed=seeds
            job=model+"_"+seed;
            folder=fullfile(runRoot,"run01","models",job);
            meta=jsondecode(fileread(fullfile(folder,"done.json")));
            h=jsondecode(fileread(fullfile(folder,"history.json")));
            a=offline(offline.job==job,:);
            assert(height(a)==1 && a.weights==string(meta.weights) && meta.epochs==1500);
            assert(isequal([h.epoch],1:1500) && all(isfinite([h.seconds]) & [h.seconds]>0));
            [v,k]=min([h.validation]);
            assert(k==a.best && abs(v-a.val)<1e-12);
            times=[times;table(job,numel(h),sum([h.seconds]),'VariableNames',{'job','epochs','seconds'})]; %#ok<AGROW>
        end
    end
    src=readtable(sensitivity,'TextType','string','VariableNamingRule','preserve');
    q=src.curve==0 & src.mV==380 & ismember(src.job,["C_50","FNO_50"]) & src.rule=="ood";
    fd=src(q,["job","curve","mV","h","D_source","condJ","adaptive_gap","shape_adaptive_gap","cosine"]);
    assert(height(fd)==14);
    writetable(times,fullfile(inputs,"training_cost.csv"));
    z=load(fullfile(refinedPost,'complete.mat'),'M');
    u=z.M(z.M.block=="corrected" & z.M.job=="TMM",:);
    assert(height(u)==107 && all(u.has_state & u.current_ok));
    alt=sortrows(u(:,["curve","mV","J"]),["curve","mV"]);
    assert(isequal(alt.mV,[385:450 310:350]'));
    o=read("extension"); o=o(o.job=="TMM" & isfinite(o.corrected_J),:);
    [found,idx]=ismember(o(:,["curve","mV"]),alt(:,["curve","mV"]));
    assert(all(found) && max(abs(o.corrected_J-alt.J(idx)))<1e-8);
    writetable(alt,fullfile(inputs,'alternative.csv'));
    writetable(fd,fullfile(inputs,"sensitivity380.csv"));
end

c=read("coverage"); c=c(c.kept>0,:);
assert(height(unique(c(:,["id","mV"])))==height(c));
tr=c(c.split=="train",:); te=c(c.split=="test",:);
assert(height(te)==171 && height(tr)==824 && sum(tr.kept-1)==10243);
near=any(te.id==tr.id' & abs(te.mV-tr.mV')<=10,2);
fprintf('Test within 10 mV at same contact: %d/%d\n',nnz(near),height(te));

s=read("seeds_main"); b=read("benchmarks"); der=read("seeds_derivatives");
for model=["FNO","A","B","C","AC"]
    fprintf('Half steps %s: ',model);
    for seed=seeds
        x=s(s.rule=="half" & s.group=="all_variants" & s.arch==model & s.seed==seed,:);
        y=b(b.rule=="half" & b.method=="pure" & b.job==model+"_"+seed,:);
        assert(height(y)==144 && height(x)==1 && x.passed==nnz(y.ok));
        fprintf('%d ',x.passed);
    end
    fprintf('\n');
end
% Align cases by contact and bias, not by order in the source files.
key=["curve","mV"];
a=b(b.rule=="aa_aitken",:);
ref=sortrows(a(a.method=="tmm" & a.job=="TMM",:),key);
assert(height(unique(ref(:,key)))==144);
common=logical(ref.ok);
E=nan(144,3,2); L=E;
for m=1:2
    for k=1:3
        job=models(m)+"_"+seeds(k);
        x=sortrows(a(a.job==job & a.method=="pure",:),key);
        assert(isequal(x(:,key),ref(:,key)));
        common=common & x.ok & x.pair;
        E(:,k,m)=x.Urel; L(:,k,m)=1e6*x.left_gap_eV;
    end
end
assert(nnz(common)==143);
for m=1:2
    z=L(common,:,m);
    assert(all(isfinite(z),'all'));
    fprintf('%s: U %.5f%%; left mean %.5f, max %.5f micro-eV across %d pairs\n',...
        models(m),100*mean(E(common,:,m),'all'),mean(z,'all'),max(z,[],'all'),numel(z));
end
t=read("response_aa"); t=sortrows(t(t.job=="FNO_2",:),key);
assert(isequal(ref(:,key),t(:,key)) && all(t.NN_ok));
q=der(der.group=="FNO_C" & der.rule=="aa_aitken" & der.seed==2 & der.arch=="FNO",:);
assert(q.rho_ge1==nnz(t.rho_hat(common)>=1));
fprintf('Seed 2, AA: %d passed; rho>1 on %d common: root form %d, full %d, same cases %d\n',...
    nnz(t.NN_ok),nnz(common),nnz(t.rho_hat(common)>1),nnz(t.rho_hat_stopped(common)>1),...
    isequal(t.rho_hat(common)>1,t.rho_hat_stopped(common)>1));
r=read("response_ood"); fd=read("sensitivity380"); o=read("ood"); tc=read("training_cost");
for model=models
    job=model+"_50";
    u=r(r.job==job & r.curve==0 & r.mV==380,:);
    assert(height(u)==1 && u.TMM_ok && u.NN_ok);
    f=sortrows(fd(fd.job==job & fd.D_source=="frozen",:),"h","descend");
    assert(isequal(round(log10(f.h)),(-5:-1:-8)') && abs(f.adaptive_gap(1)-u.adaptive_gap)<1e-9);
    fprintf('%s 380: U %.5f%%, full %.4f%%, projected %.4f%%, cosine %.5f\n',job,...
        100*u.U_rel,100*u.adaptive_gap,100*u.shape_adaptive_gap,u.cosine);
    disp(f(:,["h","condJ","adaptive_gap","cosine"]));
    x=o(o.job==job & o.curve==0 & o.stratum=="extrapolation",:);
    assert(isequal(sort(x.mV),(410:10:450)') && all(isfinite(x.Jrel+x.corrected_Jrel)));
    fprintf('%s ordinary/alternative J %.4f%% %.4f%%\n',job,100*mean(x.Jrel),100*mean(x.corrected_Jrel));
    v=tc.seconds(ismember(tc.job,model+"_"+seeds))/60;
    assert(numel(v)==3);
    fprintf('Training+validation %s median %.3f min, range %.3f-%.3f\n',model,median(v),min(v),max(v));
end
end
