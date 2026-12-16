function adaptive21
% Independent diagnostic only for the three reference sensitivity trials:
% no frozen panels in the perturbed density. Never overwrite primary columns.
p=config17; root=fullfile(p.root,'run06');
source=fullfile(root,'response','ood');
target=fullfile(root,'adaptive'); if ~isfolder(target), mkdir(target); end
p.data=target;
freeze16(p,"sensitivity",["adaptive21","linear21","rtd_device","rtd_density","rtd_step","rtd_wave","transport_frame"]);
d=rtd_device(p.ef(1)); N=d.J+1; I=eye(N);
M=table;
for b=[380 410 450]
    f=load(fullfile(source,sprintf('c0_b%03d.mat',b))); V=b/1000;
    assert(f.row.ok && f.h==1e-5 && f.ef==d.E_f);
    U=f.U; n=rtd_density(d,U,V,3);
    prev=f.z.D;
    for k=[6 7 8]
        path=char(fullfile(target,sprintf('c0_b%03d_h%d.mat',b,k)));
        h=10^(-k);
        if isfile(path)
            y=load(path); assert(isequal(y.z.U,U) && y.h==h);
            z=y.z; row=y.row;
        else
            D=nan(N);
            for j=1:N
                D(:,j)=(rtd_density(d,U+h*I(:,j),V,3)-rtd_density(d,U-h*I(:,j),V,3))/(2*h);
            end
            z=linear21(d,U,n,D,true);
            shift=(rtd_density(d,U+h,V,3)-rtd_density(d,U-h,V,3))/(2*h);
            shift_rel=norm(D*ones(N,1)-shift)/norm(shift);
            row=table(b,h,z.rho,z.rho_stopped,z.condJ,shift_rel,norm(D-prev,2)/norm(D,2),...
                norm(D-f.z.D,2)/norm(D,2),'VariableNames',{'mV','h','rho','rho_stopped','condJ',...
                'shift_rel','change','primary_gap'});
            save16(path,struct('row',row,'z',z,'h',h,'shift',shift));
        end
        prev=z.D; M=[M;row]; %#ok<AGROW>
        writetable(M,fullfile(target,'metrics.csv'));
        fprintf('%d mV h=%.0e rho %.6g shift %.4g matrix %.4g\n',b,h,z.rho,row.shift_rel,row.change);
    end
end
save16(char(fullfile(target,'complete.mat')),struct('time',datetime('now'),'metrics',M));
fprintf('ADAPTIVE_CHECK_COMPLETE\n');
end
