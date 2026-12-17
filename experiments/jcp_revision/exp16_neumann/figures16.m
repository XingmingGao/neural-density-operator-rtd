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
    main(k)=nexttile; hold on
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
    cluster{k}=z; %#ok<AGROW>
end
drawnow
for k=1:2
    z=cluster{k};
    a=inset(g,main(k),[.65 .115 .306 .255]);
    plot(a,z.seconds,100*z.U_mean,'^','Color',c(3,:),'MarkerFaceColor',c(3,:),'MarkerSize',5);
    if k==1, axis(a,[27.3 31.5 .036 .060]); else, axis(a,[12.09 12.63 .050 .080]); end
    text(a,z.seconds+.058*diff(xlim(a)),100*z.U_mean+.06*diff(ylim(a)),string(z.seed),'FontSize',10,'FontName','Times New Roman');
end
finish(g,dest,'training');
g=panel();
nexttile; hold on
for j=2:3
    z=d(d.job==jobs(j) & d.NN_ok==1,:);
    scatter(100*z.U_rel,100*z.shape_adaptive_gap,17,c(j,:),mr{j},'DisplayName',labels(j),'LineWidth',.9);
end
set(gca,'XScale','log','YScale','log','XLim',[.009 1.2],'YLim',[.002 20]); title('(a) Benchmark, half steps'); xlabel('Potential error (%)'); ylabel('Prediction discrepancy (%)'); legend('Location','northwest');
right=nexttile; hold on
for j=2:3
    z=q(q.job==jobs(j) & isfinite(q.cosine),:);
    assert(height(z)==28);
    scatter(z.norm_ratio,z.cosine,29,c(j,:),mr{j},'DisplayName',labels(j),'LineWidth',1.1);
end
set(gca,'XScale','log'); xlim([.07 3.8]); ylim([-1.1 1.12]); yline(0,':','HandleVisibility','off'); xline(1,':','HandleVisibility','off');
title('(b) Extended range, full vector'); xlabel('Predicted / observed norm'); ylabel('Cosine of angle'); legend('Location','southwest');
drawnow
a=inset(g,right,[.227 .49 .36 .30]); hold(a,'on');
for j=2:3
    z=q(q.job==jobs(j) & isfinite(q.cosine) & abs(q.norm_ratio-1)<.002,:);
    assert(all(z.cosine<1));
    scatter(a,z.norm_ratio,1-z.cosine,14,c(j,:),mr{j},'LineWidth',.85);
end
set(a,'XLim',[.998 1.002],'XTick',[.998 1 1.002],'YScale','log',...
    'YLim',[1e-9 1e-4],'YTick',[1e-8 1e-6 1e-4]);
ylabel(a,'1 - cosine');
finish(g,dest,'response');
% The full sweep and the fine continuation have different starting states.
g=panel(457);
ax=axes(g,'Position',[.089 .145 .884 .74]); hold(ax,'on');
leg=gobjects(1,5);
for m=1:2
    if m==1
        a=ax; prefix="coarse"; grid=(0:10:350)';
    else
        a=axes(g,'Position',[.15 .505 .37 .336],'FontSize',12);
        hold(a,'on'); prefix="fine"; grid=(260:330)';
    end
    for k=1:3
        for dir=["forward","reverse"]
            z=sortrows(t(t.job==jobs(k) & t.part==prefix+"_"+dir,:),'mV');
            assert(isequal(z.mV,grid));
            z.J(~z.ok | ~z.current_ok)=NaN;
            if m==2, assert(all(isfinite(z.J))); end
            style='-'; if dir=="reverse", style='--'; end
            p=plot(a,z.mV,z.J/1000,style,'Color',c(k,:),'LineWidth',1.65);
            if dir=="forward"
                p.Marker=mr{k}; p.MarkerIndices=k:4:height(z);
                p.MarkerFaceColor='w'; p.MarkerSize=4.8;
                if m==1, leg(k)=p; end
            end
        end
    end
end
set(ax,'XLim',[-2 352],'XTick',0:50:350,'YLim',[-.25 14],'YTick',0:2:14);
xlabel(ax,'Bias (mV)'); ylabel(ax,'Current density (kA/cm^2)');
set(a,'XLim',[278 307],'XTick',280:5:305,'YLim',[0 13.5],'YTick',0:4:12);
peak=max(t.J(t.job=="TMM" & t.part=="coarse_forward"))/1000;
yline(a,peak/2,':','Color',[.36 .37 .4],'LineWidth',1);
leg(4)=plot(ax,NaN,NaN,'-k'); leg(5)=plot(ax,NaN,NaN,'--k');
topkey(ax,leg,[labels(1:3),"Forward","Reverse"],.942);
finish(g,dest,'switch');

% Retain the zero-bias points and the failed AA solves on their original grids.
p=tab('pairs.csv'); p=p(p.group=="aa_seeds",:);
alt=tab('alternative.csv');
levels=["0.01495","0.04188","0.06138","0.07706","0.00562","0.17164"];
g=panel(907); leg=gobjects(1,4);
for m=1:6
    pos=[.088+.496*mod(m-1,2) .707-.313*floor((m-1)/2) .393 .208];
    ax=axes(g,'Position',pos); hold(ax,'on');
    if m==1
        first=ax;
        zoomax=axes(g,'Position',[.141 .777 .233 .119],'FontSize',11);
        hold(zoomax,'on');
    end
    if m<=4, grid=(0:10:450)'; else, grid=(0:10:350)'; end
    for k=1:4
        if k==4
            z=alt(alt.curve==m-1,:);
            if isempty(z), continue; end
            x=z.mV; y=z.J; style=':'; step=10;
        else
            z=sortrows(o(o.job==jobs(k) & o.curve==m-1,:),'mV');
            z.J(~z.ok | ~z.current_ok)=NaN;
            x=z.mV; y=z.J; style='-'; step=4;
            if m<=4
                part=sortrows(p(p.curve==m-1 & p.job==jobs(max(k,2)),:),'mV');
                if k==1
                    prefix=part.Jref;
                else
                    prefix=part.J;
                    prefix(~part.strict | ~part.current_ok)=NaN;
                end
                x=[part.mV;x]; y=[prefix;y];
            end
            assert(isequal(x,grid) && y(1)==0);
        end
        if m==1, axesList=[ax zoomax]; else, axesList=ax; end
        for a=axesList
            marks=unique([k:step:numel(x) find(isfinite(y) & [~isfinite(y(2:end));true])']);
            h=plot(a,x,y/1000,style,'Color',c(k,:),'Marker',mr{k},...
                'MarkerIndices',marks,'MarkerFaceColor','w','MarkerSize',4.7);
            if m==1 && a==ax, leg(k)=h; end
        end
    end
    if m<=4
        xline(ax,400,':','Color',[.4 .4 .4]); ticks=[0 100 200 300 400 450];
    else
        ticks=[0 100 200 300 350];
    end
    set(ax,'XLim',[-4 grid(end)+5],'XTick',ticks);
    yl=ylim(ax); ylim(ax,[-.02*yl(2) yl(2)]);
    if m==1
        set(zoomax,'XLim',[-3 455],'XTick',[0 150 300 450],'YLim',[-.4 14],'YTick',[0 6 12]);
        xline(zoomax,400,':','Color',[.4 .4 .4]);
    end
    title(ax,sprintf('(%c)   E_f = %s eV',96+m,levels(m)));
    xlabel(ax,'Bias (mV)'); ylabel(ax,'Current density (kA/cm^2)');
end
topkey(first,leg,[labels(1:3),"Alternative TMM continuation"],.977);
finish(g,dest,'extension');
end
function topkey(ax,handles,labels,center)
lg=legend(ax,handles,labels,'Orientation','horizontal','FontSize',12,'Units','normalized');
drawnow
s=lg.Position; lg.Position=[(1-s(3))/2 center-s(4)/2 s(3:4)];
end
function a=inset(g,parent,rel)
s=parent.Position;
a=axes(g,'Position',[s(1:2)+rel(1:2).*s(3:4) rel(3:4).*s(3:4)],'FontSize',10);
end
function g=panel(height)
if nargin==0, height=362; end
g=figure('Visible','off','Units','pixels','Position',[100 100 940 height],'Color','w');
set(g,'DefaultAxesFontName','Times New Roman','DefaultAxesFontSize',14,'DefaultLineLineWidth',1.4,'DefaultLineMarkerSize',5,'DefaultAxesTitleFontWeight','normal');
if nargin==0, tiledlayout(g,1,2,'TileSpacing','compact','Padding','compact'); end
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
