function figures16(root,dest)
% Inputs: the lightweight CSV directory written by release29 and output folder.
if nargin<2, dest=fullfile(root,'figures'); end
if ~isfolder(dest), mkdir(dest); end
tab=@(f) readtable(fullfile(root,f),'TextType','string','VariableNamingRule','preserve');
b=tab('benchmarks.csv'); s=tab('seeds_main.csv'); times=tab('timing.csv');
t=tab('turn.csv'); o=tab('extension.csv'); profiles=tab('profiles120.csv');
d=tab('response_half.csv'); q=tab('response_ood.csv');
assert(height(b)==67*144 && height(t)==642 && height(d)==18*144 && height(o)==336);
assert(isequal(profiles.nm,(0:135)') && all(profiles{1,2:end}==0));
c=[.08 .18 .24;.04 .36 .70;.78 .23 .06;.04 .50 .36];
mr={'o','s','^','d'};
% Display names are independent of the archived run and architecture keys.
arch=["TMM","FNO","C","UNet"];
labels=["TMM","FNO","JVP-FNO","U-Net"];
jobs=["TMM","FNO_50","C_50","UNet_50"];
g=panel();
ax=nexttile; hold on
for k=[4 2 3]
    z=b(b.job==jobs(k) & b.method=="pure" & b.rule=="aa_aitken" & b.curve==0,:);
    assert(height(z)==36);
    plot(z.mV,z.Urel*100,'-','Marker',mr{k},'Color',c(k,:),'MarkerFaceColor','w','MarkerSize',4,'DisplayName',labels(k));
end
set(ax,'YScale','log','XLim',[0 350],'XTick',0:70:350,'YLim',[1e-2 1e3]);
xlabel('Bias (mV)'); ylabel('Potential error (%)'); title('(a) Lowest contact density');
legend('Location','northeast');
ax=nexttile; hold on
for k=[4 2 3]
    z=b(b.job==jobs(k) & b.method=="pure" & b.rule=="aa_aitken" & b.curve==0 & b.mV==120,:);
    if k==4
        plot(profiles.nm,profiles.TMM,'Color',c(1,:),'LineWidth',2.5,'DisplayName','TMM');
    end
    v=profiles.(jobs(k));
    assert(abs(norm(v-profiles.TMM)/norm(profiles.TMM)-z.Urel)<1e-10);
    plot(profiles.nm,v,'-','Color',c(k,:),'Marker',mr{k},'MarkerIndices',1+k:13:136,'MarkerFaceColor','w','DisplayName',labels(k));
end
xlim([0 135]); xlabel('Position (nm)'); ylabel('U(x) - U(0) (eV)'); title('(b) Bias 120 mV');
legend('Location','southwest','NumColumns',2);
finish(g,dest,'endpoints');
g=panel();
for k=1:2
    nexttile; hold on
    cases=["half","aa"]; rules=["half","aa_aitken"];
    desc=["(a) Half steps","(b) Anderson with Aitken relaxation"];
    timing=times(times.block==cases(k) & times.method=="pure",:);
    assert(height(timing)==6 && all(timing.attempts_per_seed==144));
    p=s(s.rule==rules(k) & s.group=="FNO_C",:);
    for j=2:3
        z=sortrows(p(p.arch==arch(j),:),'seed','descend');
        % Match both axes by seed and model on the same successful cases.
        [found,loc]=ismember(z.arch+"_"+string(z.seed),timing.job);
        assert(height(z)==3 && all(found) && numel(unique(loc))==3);
        assert(all(timing.shared(loc)==z.shared & timing.passed_total(loc)==z.passed));
        z.seconds=timing.shared_s(loc);
        plot(z.seconds,100*z.U_mean,'LineStyle','none','Color',c(j,:),'Marker',mr{j},'MarkerFaceColor',c(j,:),'MarkerSize',7,'DisplayName',labels(j));
        if j==2, w=z; else
            assert(isequal(z.seed,w.seed));
            for i=1:3
                plot([w.seconds(i) z.seconds(i)],[w.U_mean(i) z.U_mean(i)]*100,'-','Color',[.5 .57 .62],'LineWidth',.75,'HandleVisibility','off');
            end
        end
    end
    if k==1, axis([20 110 .025 .115]); else, axis([10 25 .04 .215]); end
    xlabel('Solver time (s)'); ylabel('Mean potential error (%)'); title(desc(k)); legend('Location','northwest');
end
finish(g,dest,'training');
g=panel();
nexttile; hold on
for j=2:3
    z=d(d.job==jobs(j) & d.NN_ok==1,:);
    scatter(100*z.U_rel,100*z.shape_adaptive_gap,17,c(j,:),mr{j},'DisplayName',labels(j),'LineWidth',.9);
end
set(gca,'XScale','log','YScale','log','XLim',[.009 1.2],'YLim',[.002 20]); title('(a) Benchmark, half steps'); xlabel('Potential error (%)'); ylabel('Prediction discrepancy (%)'); legend('Location','northwest');
nexttile; hold on
for j=2:3
    z=q(q.job==jobs(j) & isfinite(q.cosine),:);
    assert(height(z)==28);
    scatter(z.norm_ratio,z.cosine,29,c(j,:),mr{j},'DisplayName',labels(j),'LineWidth',1.1);
end
set(gca,'XScale','log'); xlim([.07 3.8]); ylim([-1.1 1.12]); yline(0,':','HandleVisibility','off'); xline(1,':','HandleVisibility','off');
title('(b) Extended range, full vector'); xlabel('Predicted / observed norm'); ylabel('Cosine of angle'); legend('Location','southwest');
finish(g,dest,'response');
g=panel();
for m=1:2
    nexttile; hold on
    for k=1:3
        for part=["fine_forward","fine_reverse"]
            z=sortrows(t(t.job==jobs(k) & t.part==part,:),'mV');
            assert(all(z.ok & z.current_ok) && height(z)>=70);
            if part=="fine_forward", style='-'; show='on'; else, style='--'; show='off'; end
            plot(z.mV,z.J/1000,style,'Color',c(k,:),'Marker',mr{k},'MarkerIndices',k:9:height(z),'MarkerSize',4,'DisplayName',labels(k),'HandleVisibility',show);
        end
    end
    if m==1, xlim([259 331]); title('(a) Bidirectional continuation'); legend('Location','southwest');
    else, xlim([280 305]); title('(b) Switching region'); end
    xlabel('Bias (mV)'); ylabel('Current density (kA/cm^2)');
end
finish(g,dest,'switch');
g=panel();
curves=[0 5];
for m=1:2
    nexttile; hold on
    for k=1:3
        z=sortrows(o(o.job==jobs(k) & o.curve==curves(m),:),'mV');
        idx=z.mV>0; z=z(idx,:);
        assert(height(z)>0);
        z.J(~z.ok | ~z.current_ok)=NaN;
        plot(z.mV,z.J,'-','Color',c(k,:),'Marker',mr{k},'MarkerIndices',1:1+(m-1)*2:height(z),'MarkerSize',5,'DisplayName',labels(k));
        if k==1 && m==1
            plot(z.mV,z.corrected_J,':d','Color',c(4,:),'MarkerFaceColor','w','DisplayName','Corrected TMM');
        end
    end
    if m==1
        set(gca,'YScale','log','XLim',[356 454],'YLim',[800 300000]); xline(400,':','HandleVisibility','off'); title('(a) Bias extension'); legend('Location','northwest');
    else
        title('(b) High contact density'); legend('Location','northwest');
    end
    xlabel('Bias (mV)'); ylabel('Current density (A/cm^2)');
end
finish(g,dest,'extension');
end
function g=panel()
g=figure('Visible','off','Units','pixels','Position',[100 100 940 362],'Color','w');
set(g,'DefaultAxesFontName','Times New Roman','DefaultAxesFontSize',14,'DefaultLineLineWidth',1.4,'DefaultLineMarkerSize',5,'DefaultAxesTitleFontWeight','normal');
tiledlayout(g,1,2,'TileSpacing','compact','Padding','compact');
end
function finish(g,dest,name)
for a=findall(g,'type','axes')'
    set(a,'Box','on','TickDir','out','XGrid','on','YGrid','on','GridAlpha',.11,'LineWidth',.8);
end
set(findall(g,'Type','Legend'),'Box','off','FontSize',12);
exportgraphics(g,fullfile(dest,[name '.pdf']),'ContentType','vector','BackgroundColor','white');
exportgraphics(g,fullfile(dest,[name '.png']),'Resolution',135);
close(g);
end
