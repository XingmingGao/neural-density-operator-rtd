function plot16(p,out,records,corr)
% All profiles are the electrostatic energy relative to the left contact.
% Failed attempts are gaps, not zero currents. Auxiliary records are separate.
keys=["TMM","FNO_50","C_50","corrected"];
names=["TMM","FNO","FNO + directional loss","TMM, local correction"];
cols=[.78 .22 .08; .10 .34 .67; .46 .27 .62; .02 .46 .35];
styles=["-","--","-.",":"];
if nargin==0
    p=config16; out=fullfile(p.data,'preview');
    if ~isfolder(out), mkdir(out); end
    profiles(p,out,"TMM",names(1),cols(1,:),styles(1),[0 0],[350 400],"coarse","frame_check");
    return
end
present=[ismember(keys(1:3),unique(records.job)),true];
keys=keys(present); names=names(present); cols=cols(present,:); styles=styles(present);
fig=figure('Visible','off','Color','w','Position',[20 30 1140 445]);
lay=tiledlayout(fig,1,2,'Padding','compact','TileSpacing','compact');
for c=[0 4]
    ax=nexttile(lay); hold(ax,'on'); ax.YScale='log';
    for k=1:numel(keys)
        if keys(k)=="corrected"
            z=corr(corr.curve==c,:);
            x=z.mV; y=z.J;
            if c==4
                pos=find(x==334); x=[x(1:pos-1);NaN;x(pos:end)]; y=[y(1:pos-1);NaN;y(pos:end)];
            end
        else
            z=records(records.scale=="fine" & records.job==keys(k) & records.curve==c,:);
            x=z.mV; y=z.J; y(~z.current_ok)=NaN;
        end
        plot(ax,x,y,'LineStyle',styles(k),'Color',cols(k,:),'LineWidth',2,'DisplayName',names(k));
    end
    if c==0, ylabel('Current density (A/cm^2)'); end
    xlabel('Bias (mV)'); title(sprintf('E_f = %.6f eV',p.ef(c+1)/1.60218),'FontWeight','normal');
    ax.FontName='Arial'; ax.FontSize=12; ax.YGrid='on'; ax.GridAlpha=.14; box on;
end
leg=legend('Orientation','horizontal','Box','off'); leg.Layout.Tile='south';
publish_fig(fig,out,'windows');
profiles(p,out,keys,names,cols,styles,[0 4],[420 334],"fine","potentials");
end

function profiles(p,out,keys,names,cols,styles,curves,points,scale,label)
fig=figure('Visible','off','Color','w','Position',[20 30 1140 445]);
lay=tiledlayout(fig,1,2,'Padding','compact','TileSpacing','compact');
pointsOut=table;
for a=1:numel(points)
    ax=nexttile(lay); hold(ax,'on');
    b=points(a); c=curves(a); d=rtd_device(p.ef(c+1));
    for k=1:numel(keys)
        key=keys(k); file=sprintf('b%03d.mat',b);
        if key=="corrected"
            s=load(fullfile(p.data,'corrected',sprintf('c%d',c),file));
            e=s.e; ok=s.ok;
        else
            s=load(fullfile(p.data,'paths',scale,key,sprintf('c%d',c),file));
            e=s.endpoint; ok=s.a.passed;
        end
        energy=nan(size(d.x)); txt=names(k);
        if ok
            v=transport_frame(d,e.U,e.V);
            assert(isequal(e.v,v) && v(1)==0);
            energy=v/d.ev;
        else
            txt=txt+" (not converged)";
        end
        plot(d.x,energy,'Color',cols(k,:),'LineStyle',styles(k),'LineWidth',1.8,'DisplayName',txt);
        sub=table(repmat(key,numel(d.x),1),repmat(c,numel(d.x),1),repmat(b,numel(d.x),1),...
            d.x,energy,'VariableNames',{'method','curve','mV','x_nm','shifted_energy_eV'});
        pointsOut=[pointsOut;sub]; %#ok<AGROW>
    end
    if a==1, ylabel('U(x) - U(0)  (eV)'); end
    E=pointsOut.shifted_energy_eV(pointsOut.mV==b);
    if any(isfinite(E))
        h=max(.005,.07*(max(E)-min(E)));
        ylim([min(E)-h max(E)+h]);
    end
    xlabel('Position (nm)'); xlim([0 135]); xticks([0 25 50 75 100 135]);
    title(sprintf('E_f = %.6f eV,   V = %.3f V',d.E_f/d.ev,b/1000),'FontWeight','normal');
    ax.FontName='Arial'; ax.FontSize=12; ax.YGrid='on'; ax.GridAlpha=.14; box on;
    legend('Location','southwest','Box','off','FontSize',10);
end
writetable(pointsOut,fullfile(out,label+".csv"));
publish_fig(fig,out,label);
end

function publish_fig(fig,out,name)
exportgraphics(fig,fullfile(out,string(name)+".png"),'Resolution',150);
exportgraphics(fig,fullfile(out,string(name)+".pdf"),'ContentType','vector');
close(fig);
end
